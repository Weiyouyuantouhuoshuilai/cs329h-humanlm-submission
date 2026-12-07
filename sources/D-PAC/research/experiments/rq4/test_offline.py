"""No-GPU acceptance using the real Torchdata checkpoint format."""
import io
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import torch
from torchdata.stateful_dataloader import StatefulDataLoader

from humanlm_project.io import digest, write_json
from humanlm_project.rq4.driver import PACSampler
from humanlm_project.rq4.pac import ARMS, BATCH, GROUP, Controller, step_statistics


class Dataset:
    state_names = ARMS

    def __init__(self, rows):
        self._original_len = rows
        self.ids = [f"id-{i}" for i in range(rows)]
        self.dataframe = {"extra_info": [{"research_sample_id": v} for v in self.ids]}

    def __getitem__(self, i):
        return i

    def __len__(self):
        return self._original_len * len(ARMS)


class DriverTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.run_dir = Path(folder.name)
        self.data = Dataset(4000)
        self.indices = torch.randperm(len(self.data), generator=torch.Generator().manual_seed(0)).tolist()
        bundle = self.run_dir / "bundle.json"
        write_json(bundle, {"indices": self.indices, "permutation_sha256": digest(self.indices),
                            "ids_sha256": digest(self.data.ids), "seed": 0})
        self.cfg = SimpleNamespace(research=SimpleNamespace(pac_bundle=bundle))

    def loader(self, state=None):
        sampler = PACSampler(self.data, self.cfg)
        loader = StatefulDataLoader(self.data, sampler=sampler, batch_size=BATCH, num_workers=0, drop_last=True)
        if state is not None:
            loader.load_state_dict(state)
        return loader, sampler, iter(loader)

    def observe(self, sampler, batch, step, signal=0):
        # Reverse the post-rollout order to exercise native DP balancing. Huge
        # masked-out values must never enter either training statistic.
        info, uids, advantages, rewards, masks = [], [], [], [], []
        for i in batch[::-1]:
            arm = sampler.state.arm(i)
            for j in range(GROUP):
                info.append({"state_name": arm, "research_sample_id": self.data.ids[i % len(self.data.ids)]})
                uids.append(str(i))
                a = 0.8 if signal == 0 or arm == ARMS[signal - 1] else 0.04
                advantages.append([a * (-1 if j % 2 else 1), 1000, 1000])
                rewards.append([(j + 1) / 5 if signal == 0 else
                                float(arm == ARMS[signal - 1]), 1000, 1000])
                masks.append([True, False, False])
        tensors = {"token_level_rewards": torch.tensor(rewards), "advantages": torch.tensor(advantages),
                   "response_mask": torch.tensor(masks)}
        metrics = {}
        sampler.commit_batch(SimpleNamespace(batch=tensors, non_tensor_batch={"uid": uids, "extra_info": info}),
                             step, metrics, self.run_dir)
        self.assertTrue(all(v <= 1 for k, v in metrics.items() if k.endswith("/abs_adv")))
        return metrics

    @staticmethod
    def snapshot(loader):
        blob = io.BytesIO()
        torch.save(loader.state_dict(), blob)
        blob.seek(0)
        return torch.load(blob, weights_only=False)

    def test_native_loader_feedback_and_resume(self):
        loader, sampler, iterator = self.loader()
        seen = set()
        for step in range(1, 51):
            indices = next(iterator).tolist()
            self.assertEqual(indices, self.indices[(step - 1) * BATCH:step * BATCH])
            seen.update(indices)
            metrics = self.observe(sampler, indices, step)
            self.assertAlmostEqual(metrics["pac/stance/abs_adv"], 0.8)
        at50 = self.snapshot(loader)
        continuous51 = next(iterator).tolist()
        a_loader, a_sampler, a_iter = self.loader(at50)
        _, b_sampler, b_iter = self.loader(at50)
        self.assertEqual(continuous51, next(a_iter).tolist())
        self.assertEqual(continuous51, next(b_iter).tolist())
        self.observe(sampler, continuous51, 51, signal=1)
        self.observe(a_sampler, continuous51, 51, signal=1)
        self.observe(b_sampler, continuous51, 51, signal=6)
        at51 = self.snapshot(a_loader)
        continued52 = next(iterator).tolist()
        self.assertEqual(continued52, next(a_iter).tolist())
        other52 = next(b_iter).tolist()
        self.assertNotEqual(continued52, other52)
        a_counts = Counter(map(a_sampler.state.arm, continued52))
        b_counts = Counter(map(b_sampler.state.arm, other52))
        self.assertNotEqual(a_counts, b_counts)
        print("step 52 two feedback vectors:", dict(a_counts), dict(b_counts), flush=True)

        _, old_sampler, restored = self.loader(at51)
        resumed52 = next(restored).tolist()
        self.assertEqual(continued52, resumed52)
        self.assertEqual(a_sampler.state.controller.state_dict(), old_sampler.state.controller.state_dict())
        seen.update(continuous51)
        for step in range(52, 201):
            a = continued52 if step == 52 else next(a_iter).tolist()
            b = resumed52 if step == 52 else next(restored).tolist()
            self.assertEqual(a, b)
            self.assertEqual(len(set(a) - seen), 32)
            self.assertGreaterEqual(min(Counter(map(a_sampler.state.arm, a)).values()), 2)
            seen.update(a)
            self.observe(a_sampler, a, step)
            self.observe(old_sampler, b, step)
        self.assertEqual(len(seen), 6400)
        self.assertEqual(a_sampler.state_dict(), old_sampler.state_dict())
        self.assertEqual(self.snapshot(a_loader)["_num_yielded"], 200)
        with self.assertRaises(StopIteration):
            next(a_iter)

    def test_missing_is_distinct_from_zero_and_no_upper_quota(self):
        zeros = [(0, 0, True)] * 4
        masked = [(0, 0, False)] * 4
        obs = step_statistics({"stance": [zeros, masked]})
        self.assertEqual(obs["stance"]["observed"], 1)
        self.assertEqual(obs["stance"]["abs_adv"], 0)
        self.assertEqual(obs["stance"]["zero_variance_rate"], 1)
        self.assertIsNone(obs["belief"]["abs_adv"])
        controller = Controller()
        controller.posterior["stance"] = (1e6, 1.)
        import random
        self.assertEqual(controller.allocate(random.Random(0))["stance"], 22)


if __name__ == "__main__":
    unittest.main(verbosity=2)
