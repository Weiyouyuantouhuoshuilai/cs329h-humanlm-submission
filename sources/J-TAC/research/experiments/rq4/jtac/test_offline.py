"""Offline acceptance for the J-TAC sampler, native routing and endpoint plan."""
import ast
from collections import Counter
import copy
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
from typing import Optional
import unittest
from unittest.mock import patch

import numpy as np
import torch
from omegaconf import OmegaConf
from torchdata.stateful_dataloader import StatefulDataLoader
from verl import DataProto
from verl.utils.import_utils import load_extern_object

from humanlm_project.checkpoint_retention import checkpoint_files
from humanlm_project.identity_mode import set_identity_fix
from humanlm_project.io import digest, read_json, write_json
from humanlm_project.research_evaluation import generation_manifest, requests_for
from humanlm_project.research_runtime import compile_launch
from humanlm_project.research_scoring import score_jobs
from humanlm_project.rq4.jtac import driver
from humanlm_project.rq4.jtac.config import ARMS, BATCH, GROUP, HORIZON, RUN_ID, STEPS, baseline
from humanlm_project.rq4.jtac.evaluation import EVAL_TASKS, pin_committed_checkpoint, plan, verify_panel
from humanlm_project.rq4.jtac.launch import settings, verify_resolved
from humanlm_project.rq4.jtac.sampling import JointSchedule
from humanlm_project.rq4.tac.config import PROJECTION_DIM
from humanlm_project.rq4.tac.sampling import Schedule

PROJECT = Path(__file__).resolve().parents[4]


class Rows:
    def __init__(self):
        self._original_len = BATCH * HORIZON
        self.state_names = ARMS
        self.is_train = True
        self.ids = tuple(f"row-{i}" for i in range(self._original_len))
        self.dataframe = {"extra_info": [{"research_sample_id": value} for value in self.ids]}

    def __len__(self):
        return self._original_len * len(ARMS)

    def __getitem__(self, index):
        return index

    def info(self, index):
        arm, row = divmod(index, self._original_len)
        return {"state_name": ARMS[arm], "research_sample_id": self.ids[row]}


def make_loader(directory):
    dataset = Rows()
    document = directory / "manifest.json"
    manifest = {"ids": dataset.ids, "active_tasks": ARMS}
    write_json(document, manifest)
    frozen = baseline()
    frozen["science"]["training_manifest_sha256"] = digest(manifest)
    sampler_type = load_extern_object(str(Path(driver.__file__)), "JointTACSampler")
    config = OmegaConf.create({"research": {"tac_manifest": str(document)}})
    with patch.dict(sampler_type.__init__.__globals__, {"baseline": lambda: frozen}):
        sampler = sampler_type(dataset, config)
    return dataset, sampler, StatefulDataLoader(dataset, sampler=sampler, batch_size=BATCH,
                                               num_workers=0, drop_last=True)


def advance(step, iterator, sampler, dataset, directory):
    indices = next(iterator).tolist()
    info = [dataset.info(index) for index in indices]
    raw = DataProto.from_dict(tensors={"rows": torch.tensor(indices)},
                             non_tensors={"extra_info": np.array(info, dtype=object)})
    sampler.verify_batch(raw, step)
    rng = torch.Generator().manual_seed(step)
    ordering = torch.randperm(BATCH * GROUP, generator=rng).numpy()
    uids = (ordering // GROUP).tolist()
    advantages = torch.randn((BATCH * GROUP, 5), generator=rng) * max(1, step) / 30
    mask = torch.ones_like(advantages, dtype=torch.bool)
    rollout = DataProto.from_dict(
        tensors={"advantages": advantages, "response_mask": mask},
        non_tensors={"uid": np.array(uids, dtype=object),
                     "extra_info": np.array([info[uid] for uid in uids], dtype=object)},
    )
    sampler.verify_batch(rollout, step, rollouts=True)
    metrics = {}
    sampler.commit_batch(rollout, step, torch.randn(PROJECTION_DIM, generator=rng).tolist(),
                         metrics, directory)
    return indices, read_json(directory / "tac_steps" / f"{step:04d}.json"), metrics


def native_function(file, name, namespace):
    node, = [node for node in ast.walk(ast.parse(file.read_text()))
             if isinstance(node, ast.FunctionDef) and node.name == name]
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(file), "exec"), namespace)
    return namespace[name]


class Acceptance(unittest.TestCase):
    def test_200_step_trace_and_checkpoint_replay(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            dataset, sampler, loader = make_loader(directory)
            iterator = iter(loader)
            trace = []
            stop_steps = (25, 35, 50)
            for step in range(1, 201):
                trace.append(advance(step, iterator, sampler, dataset, directory))
                if step in stop_steps:
                    torch.save(loader.state_dict(), directory / f"data-{step}.pt")
            final = sampler.state_dict()
            for stop in stop_steps:
                dataset2, sampler2, loader2 = make_loader(directory)
                loader2.load_state_dict(torch.load(directory / f"data-{stop}.pt", weights_only=False))
                iterator2 = iter(loader2)
                for step in range(stop + 1, 201):
                    self.assertEqual(advance(step, iterator2, sampler2, dataset2, directory), trace[step - 1])
                self.assertEqual(sampler2.state_dict(), final)
            reports = [report for _, report, _ in trace]
            self.assertTrue(all(report["warmup"] for report in reports[:35]))
            for start in range(0, 35, 7):
                self.assertEqual(set(r["task"] for r in reports[start:start + 7]), set(ARMS))
            self.assertEqual(Counter(r["task"] for r in reports[:35]), dict.fromkeys(ARMS, 5))
            self.assertEqual(reports[34]["cumulative_prompt_exposures"], dict.fromkeys(ARMS, 160))
            self.assertFalse(reports[35]["warmup"])
            self.assertTrue(all(0 < p < 1 for p in reports[35]["selection_probabilities"].values()))
            self.assertAlmostEqual(sum(reports[35]["selection_probabilities"].values()), 1.0)
            self.assertEqual(sum(k.startswith("transfer/pairwise/") for k in reports[35]["metrics"]), 42)
            self.assertEqual(sum(reports[-1]["cumulative_prompt_exposures"].values()), 6400)
            all_indices = [index for indices, _, _ in trace for index in indices]
            self.assertEqual(len(all_indices), len(set(all_indices)))
            self.assertTrue(all(r["prompt_count"] == 32 and r["rollout_count"] == 128 for r in reports))

    def test_foreign_checkpoint_rejected(self):
        rows = HORIZON * BATCH
        d = Schedule(rows, "d")
        j = JointSchedule(rows, "j")
        with self.assertRaisesRegex(ValueError, "task list"):
            j.load_state_dict(d.state_dict())
        with self.assertRaisesRegex(ValueError, "identity"):
            JointSchedule(rows, "other-J-TAC").load_state_dict(j.state_dict())

    def test_actual_resolved_native_path_and_response_routing(self):
        resolved = read_json(PLAN_DIRECTORY / "resolved.json")
        config, bindings, _ = settings(PROJECT, RUNTIME, 200)
        verify_resolved(resolved, bindings)
        recipe = RUNTIME / "recipe/humanlm"
        data = resolved["data"]
        reward = resolved["reward_model"]["reward_kwargs"]
        self.assertEqual(data["custom_cls"]["name"], "StateDataset")
        self.assertTrue(data["enable_hetero_think"])
        self.assertTrue(data["apply_chat_template_kwargs"]["enable_thinking"])
        self.assertTrue(reward["separate_generation"])
        state_config = read_json(recipe / "state_config/sebvgcr.json")
        self.assertEqual(tuple(state_config), ARMS)
        response = state_config["response"]
        self.assertEqual(response["desc"], "HUMAN's actual written comment or reply text.")
        from humanlm_project.official_persona import format_persona
        prompt = native_function(
            recipe / "state_dataset.py", "_get_state_system_prompt",
            {"Optional": Optional, "json": json,
             "format_persona": format_persona},
        )
        response_template = (recipe / "state_config" / response["system_prompt"]).read_text().strip()
        dataset = SimpleNamespace(state_system_prompts={"response": response_template})
        row = {"extra_info": {"persona": "fixture-persona"}}
        text = prompt(dataset, row, "response")
        self.assertIn("fixture-persona", text)
        self.assertIn("<response>", text)
        setup_split = native_function(recipe / "reward_function.py", "_setup_split",
                                      {"copy": copy, "OmegaConf": OmegaConf})
        manager = SimpleNamespace(state=ARMS, enable_state=reward["enable_state"],
            _train_metrics_cfg=reward.get("train_metrics", {"response": {
                "state_reward": {"weight": 1.0, "kwargs": {}},
            }}))
        with patch("builtins.print"):
            setup_split(manager, False)
        self.assertEqual(set(manager.field_to_metrics), set(ARMS))
        self.assertEqual(manager.field_to_metrics["response"], {"state_reward": {"weight": 1.0, "kwargs": {}}})
        with self.assertRaisesRegex(ValueError, "Cross-run restore"):
            compile_launch(config, bindings, resume="/workspace/humanlm-cache/research/rq4-tac-v1/runs/rq4-tac-q-native-v1/global_step_25")

    def test_fixed_panel_and_scoring_dimensions(self):
        config, bindings, _ = settings(PROJECT, RUNTIME, 200)
        recipe = Path(read_json(PLAN_DIRECTORY / "evaluation.json")["recipe"])
        evaluation = plan(config, recipe)
        self.assertEqual(tuple(map(int, evaluation["endpoints"])), STEPS[1:])
        self.assertEqual(evaluation["panel"]["size"], 500)
        self.assertEqual(len(evaluation["metrics"]), 13)
        sample = {"sample_id": "fixture", "row_hash": "fixture-hash", "user_id": "u1",
                  "persona": {}, "prompt": [{"content": "Earlier reply", "metadata": {"author": "u1"}}],
                  "completion": "A synthetic reference"}
        samples = [{**sample, "sample_id": f"fixture-{i}"} for i in range(500)]
        proof = {"size": 500, "sha256": digest(samples),
                 "sample_order_sha256": digest([r["sample_id"] for r in samples])}
        verify_panel(samples, proof)
        with self.assertRaisesRegex(ValueError, "exact ordered"):
            verify_panel(list(reversed(samples)), proof)
        with self.assertRaisesRegex(ValueError, "exact ordered"):
            verify_panel([{**samples[0], "completion": "Changed"}, *samples[1:]], proof)
        self.addCleanup(set_identity_fix, True)
        set_identity_fix(False)
        model = config["science"]["initial_model"]
        with tempfile.TemporaryDirectory() as temp:
            manifest_fixture = Path(temp) / "identity.json"
            write_json(manifest_fixture, {"synthetic": True})
            with patch("humanlm_project.identity.MANIFEST", manifest_fixture):
                protocol, requests = requests_for([sample], model, split="validation",
                                                  recipe=recipe, tasks=list(EVAL_TASKS))
        manifest = generation_manifest(target="fixture", model=model, protocol=protocol,
                                       requests=requests, sample_count=1, deadline_unix=1)
        generations = [{**row, "status": "generated", "parsed": {"value": "x"}, "raw_generation": "x",
                        "generation_sha256": hashlib.sha256(b"x").hexdigest()}
                       for row in requests]
        jobs = score_jobs(manifest, requests, generations, [sample], {"model": "offline-fixture"})
        self.assertEqual(len(requests), 7)
        self.assertEqual({j["metric"] for j in jobs},
                         {"response", "response_states", *[f"direct_{arm}" for arm in ARMS[:-1]]})

    def test_save_hook_protects_export_source(self):
        with tempfile.TemporaryDirectory() as temp:
            run = Path(temp) / "runs" / RUN_ID
            source = run / "global_step_25"
            for file in checkpoint_files(source, 2):
                file.parent.mkdir(parents=True, exist_ok=True)
                file.write_bytes(b"fixture")
            (run / "latest_checkpointed_iteration.txt").write_text("25\n")
            pin_committed_checkpoint(run, 2, 25)
            pin = run / ".evaluation_sources" / "global_step_25"
            for original, protected in zip(checkpoint_files(source, 2), checkpoint_files(pin, 2), strict=True):
                self.assertTrue(original.samefile(protected))


if __name__ == "__main__":
    import os
    PLAN_DIRECTORY = Path(os.environ["JTAC_OFFLINE_PLAN"])
    RUNTIME = Path(read_json(PLAN_DIRECTORY / "bindings.json")["runtime_root"])
    unittest.main()
