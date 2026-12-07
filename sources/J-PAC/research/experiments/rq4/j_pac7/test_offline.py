"""J-PAC-7 CPU acceptance with native VERL DataProto and StatefulDataLoader."""
import ast
import io
import random
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from torchdata.stateful_dataloader import StatefulDataLoader
from verl import DataProto
from verl.trainer.ppo.core_algos import compute_grpo_outcome_advantage

from humanlm_project.io import digest, read_json, write_json
from humanlm_project.rq4.j_pac7.driver import JointPACSampler
from humanlm_project.rq4.j_pac7.sampling import ARMS, BATCH, GROUP, STOP, uniform_quota


class FrozenDataset:
    state_names = ARMS

    def __init__(self, size=4000):
        self._original_len = size
        self.ids = [f"sample-{i}" for i in range(size)]
        self.dataframe = {"extra_info": [{"research_sample_id": sid} for sid in self.ids]}

    def __len__(self):
        return self._original_len * len(ARMS)

    def __getitem__(self, index):
        return index


class OfflineTest(unittest.TestCase):
    def test_rotation(self):
        quotas = [uniform_quota(step) for step in range(51, 201)]
        self.assertTrue(all(sum(q.values()) == 12 and sorted(q.values()) == [1, 1, 2, 2, 2, 2, 2]
                            for q in quotas))
        for start in range(len(quotas)-6):
            self.assertTrue(all(sum(q[a] for q in quotas[start:start+7]) == 12 for a in ARMS))

    def test_real_loader_resume_50_and_response_feedback_51(self):
        with tempfile.TemporaryDirectory(prefix="j-pac7-test-") as d:
            folder = Path(d)
            dataset = FrozenDataset()
            ids = dataset.ids
            indices = list(range(len(dataset)))
            random.Random(52).shuffle(indices)
            bundle = folder / "sampler.json"
            write_json(bundle, {"indices": indices, "ids_sha256": digest(ids), "permutation_sha256": digest(indices), "seed": 0})
            cfg = OmegaConf.create({"research": {"pac_bundle": str(bundle)}, "max_response_length": 1024})

            def open_loader(saved=None):
                sampler = JointPACSampler(dataset, cfg)
                loader = StatefulDataLoader(dataset, batch_size=BATCH, sampler=sampler,
                                            num_workers=0, drop_last=True)
                if saved is not None:
                    loader.load_state_dict(saved)
                return sampler, loader, iter(loader)

            def observe(sampler, indices, step, out, *, response_reward=0.5):
                uid, info, scores = [], [], []
                for i in reversed(indices):
                    arm = sampler.state.arm(i)
                    for candidate in range(GROUP):
                        uid.append(str(i))
                        info.append({"state_name": arm, "research_sample_id": ids[i % len(ids)]})
                        center = response_reward if arm == "response" else 0.5
                        scores.append(center + (candidate - 1.5) * 0.1)
                count = len(scores)
                mask = torch.tensor([[True, False]] * count)
                values = torch.tensor([[v, 0.0] for v in scores])
                adv, _ = compute_grpo_outcome_advantage(values, mask, np.array(uid, dtype=object))
                values[:, 1] = 123.0  # the hook must ignore out-of-mask values
                adv[:, 1] = -999.0
                batch = DataProto.from_dict(
                    tensors={"response_mask": mask, "advantages": adv, "token_level_rewards": values},
                    non_tensors={"uid": np.array(uid, dtype=object), "extra_info": np.array(info, dtype=object)},
                )
                metrics = {}
                sampler.commit_batch(batch, step, metrics, str(folder/out))
                return read_json(folder/out/"pac_steps"/f"{step:04d}.json"), metrics

            def checkpoint(loader):
                content = io.BytesIO()
                torch.save(loader.state_dict(), content)
                content.seek(0)
                return torch.load(content, weights_only=False)

            native, loader, batches = open_loader()
            consumed = set()
            for step in range(1, 51):
                batch = next(batches).tolist()
                self.assertEqual(batch, indices[(step-1)*32:step*32])
                consumed.update(batch)
                observe(native, batch, step, "continuous")
            saved50 = checkpoint(loader)
            branch_a, a_loader, a_iter = open_loader(saved50)
            branch_b, _, b_iter = open_loader(saved50)
            batch51 = next(batches).tolist()
            self.assertEqual(batch51, next(a_iter).tolist())
            self.assertEqual(batch51, next(b_iter).tolist())
            consumed.update(batch51)
            self.assertIn("response", map(native.state.arm, batch51))
            with self.assertRaises(RuntimeError):
                branch_a.state_dict()
            first, _ = observe(native, batch51, 51, "continuous", response_reward=0.85)
            a, metrics = observe(branch_a, batch51, 51, "branch_a", response_reward=0.85)
            b, _ = observe(branch_b, batch51, 51, "branch_b", response_reward=0.15)
            self.assertEqual(first, a)
            self.assertAlmostEqual(metrics["pac/response/abs_adv"], 0.77459067, places=6)
            self.assertAlmostEqual(a["tasks"]["response"]["reward"], 0.85)
            self.assertAlmostEqual(b["tasks"]["response"]["reward"], 0.15)
            self.assertGreater(a["tasks"]["response"]["posterior"][0], b["tasks"]["response"]["posterior"][0])
            self.assertEqual(len(read_json(folder/"branch_a/pac_diagnostics/0051.json")["thompson_draws"]), 20)
            saved51 = checkpoint(a_loader)
            batch52 = next(batches).tolist()
            self.assertEqual(batch52, next(a_iter).tolist())
            other52 = next(b_iter).tolist()
            self.assertNotEqual(batch52, other52)
            qa = Counter(map(native.state.arm, batch52))
            qb = Counter(map(native.state.arm, other52))
            self.assertNotEqual(qa, qb)
            print("same step51 batch, response reward .85 vs .15 => step52 quotas", dict(qa), dict(qb))

            restored, restored_loader, restored_iter = open_loader(saved51)
            self.assertEqual(batch52, next(restored_iter).tolist())
            self.assertEqual(native.state.controller.last_draws, restored.state.controller.last_draws)
            for step in range(52, STOP+1):
                original = batch52 if step == 52 else next(batches).tolist()
                replay = batch52 if step == 52 else next(restored_iter).tolist()
                self.assertEqual(original, replay)
                self.assertEqual(len(set(original)-consumed), BATCH)
                consumed.update(original)
                observe(native, original, step, "continuous")
                observe(restored, replay, step, "restored")
            self.assertEqual(len(consumed), BATCH * STOP)
            self.assertEqual(checkpoint(loader), checkpoint(restored_loader))
            self.assertEqual(native.state.exposures, restored.state.exposures)
            self.assertEqual(sum(native.state.adaptive.values()), 3000)
            with self.assertRaises(StopIteration):
                next(restored_iter)

    def test_hooks_are_inside_actor_batch_loop(self):
        import os
        runtime = os.environ.get("J_PAC7_TEST_RUNTIME")
        if runtime is None:
            self.skipTest("Provide built native runtime path")
        source = (Path(runtime)/"verl/trainer/ppo/ray_trainer.py").read_text()
        tree = ast.parse(source)
        fit = next(node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == "fit")
        calls = {node.func.attr: node.lineno for node in ast.walk(fit)
                 if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                 and node.func.attr in ("verify_step", "commit_batch", "_save_checkpoint", "_update_actor")}
        self.assertLess(calls["verify_step"], calls["_update_actor"])
        self.assertLess(calls["_update_actor"], calls["commit_batch"])
        self.assertLess(calls["commit_batch"], calls["_save_checkpoint"])
        loop = next(node for node in ast.walk(fit) if isinstance(node, ast.For)
                    and isinstance(node.target, ast.Name) and node.target.id == "batch_dict")
        constrained = {n.lineno for n in ast.walk(loop) if isinstance(n, ast.Call)}
        self.assertTrue(set(calls.values()).issubset(constrained))


if __name__ == "__main__":
    unittest.main(verbosity=2)
