#!/usr/bin/env python3
"""Run the ordinary D response learner with the frozen D-TAC-200 predictor."""
import argparse
import fcntl
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))
from humanlm_project.io import digest, read_json, write_json

RESEARCH = Path("/workspace/humanlm-cache/research")
TAC = RESEARCH / "d-tac-20261204"
TAC_RUN = RESEARCH / "rq4-tac-v1/runs/rq4-tac-q-native-v1"
TAC_EVAL = TAC / "endpoints/evaluations/TAC_200"
EXPERTS = RESEARCH / "e-core200-v3"
ROOT = RESEARCH / "d-tac-response-20261205"
CONTROL = ROOT / "control"
RUN_ID = "d-tac-response-q-native-20261205-v1"
STAGE_ID = "d_tac_response_200"
BASE = Path("/workspace/restored-j-orig/evaluations/Jorig0")
STEPS = [0, 25, 75, 125, 175, 200]


def eligible_cleanup():
    candidates = (
        (EXPERTS / "runs/rq3-e2-q0-core200-v3", EXPERTS / "endpoints/e2/evaluations/E2_175"),
        (EXPERTS / "runs/rq3-responder-q0-core-v3", EXPERTS / "responder-preparation/endpoints/evaluations/ERQ_175_D"),
        (TAC_RUN, TAC / "endpoints/evaluations/TAC_175"),
    )
    changes = []
    for run, panel in candidates:
        # Retain inference weights and the complete 200-step native checkpoint.
        target = run / "global_step_175"
        if not target.exists():
            continue
        if not target.is_dir() or target.is_symlink() or target.resolve().parent != run.resolve():
            raise ValueError("Unexpected intermediate checkpoint location")
        final = read_json(run / "latest_recovery_receipt.json")
        exported = read_json(run / "export_verification_step_175.json")
        if final["step"] != 200 or exported["status"] != "passed" or exported["model"]["step"] != 175:
            raise ValueError("Intermediate cleanup requires verified inference and final recovery")
        inference = Path(exported["model"]["path"])
        if not all((inference / name).is_file() and (inference / name).stat().st_size == metadata["bytes"]
                   for name, metadata in exported["files"].items()):
            raise ValueError("Intermediate inference files differ from their receipt")
        if not (run / "global_step_200/data.pt").exists() or not (panel / "summary.json").exists():
            raise ValueError("Intermediate cleanup requires the final state and completed evaluation")
        before = shutil.disk_usage(ROOT).free
        shutil.rmtree(target)
        changes.append({"checkpoint": str(target), "retained_inference": exported["model"]["path"],
                        "retained_final_step": 200, "released_bytes": shutil.disk_usage(ROOT).free - before})
        write_json(CONTROL / "cleanup.json", changes)


def await_predictor():
    stage = TAC / "launch/stage.json"
    while True:
        checkpoint = TAC_RUN / "latest_recovery_receipt.json"
        steps = [TAC / "endpoints/evaluations" / f"TAC_{s}" / "summary.json" for s in STEPS]
        if checkpoint.is_file() and read_json(checkpoint)["step"] == 200 and all(p.exists() for p in steps):
            return
        if stage.is_file() and time.time() >= read_json(stage)["deadline_unix"]:
            raise TimeoutError("The authorized D-TAC training or evaluation has not completed")
        time.sleep(15)


def prepare():
    source = CONTROL / "predictor-source"
    paths = read_json(EXPERTS / "actual-assets.json")
    assets = {**paths, "base_eval": str(BASE), "Q_model_path": paths["model_path"],
              "Q_model_receipt": paths["model_receipt"]}
    write_json(source / "assets.json", assets)
    bindings = read_json(TAC / "launch/bindings.json")
    bindings.pop("tac_manifest", None)
    write_json(source / "D-state.bindings.json", bindings)
    sample_file = Path(assets["validation_samples"])
    if read_json(sample_file) != read_json(TAC_EVAL / "samples.json"):
        raise ValueError("D-TAC predictor and response panel differ")
    target = ROOT / "inputs/validation500/samples.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        target.symlink_to(sample_file)
    panel = read_json(sample_file)
    j0 = read_json(Path(assets["Q_model_receipt"]))
    alias = read_json(EXPERTS / "responder-preparation/endpoints/evaluations/ERQ_0/manifest.json")["model"]
    if alias["revision"] != j0["model"]["revision"]:
        raise ValueError("J0 reference or initializer changed")
    write_json(CONTROL / "Q.model_receipt.json", {**j0, "model": alias, "model_identity": digest(alias)})
    # Direct D0 requests keep their original public request identity.
    baseline_path = Path(read_json(BASE / "manifest.json")["model"]["path"])
    if not baseline_path.exists():
        baseline_path.symlink_to(Path(assets["Q_model_path"]), target_is_directory=True)
    write_json(CONTROL / "requested-panel500.json", {"sample_ids": [s["sample_id"] for s in panel],
               "panel_sha256": digest(panel), "strict_input_limit": 5120})
    subprocess.run([sys.executable, str(PROJECT / "scripts/prepare_d_response_native.py"),
                    "--source-control", str(source), "--output", str(CONTROL / "bundle"),
                    "--storage-root", str(ROOT), "--runtime-root", str(PROJECT / "runtime"),
                    "--run-id", RUN_ID, "--predictor-run", str(TAC_RUN),
                    "--predictor-evaluation", str(TAC_EVAL)], cwd=PROJECT, check=True)


def start_script(name, env, *args):
    with (CONTROL / name.replace(".py", ".log")).open("a") as log:
        return subprocess.Popen([sys.executable, "-u", str(PROJECT / "scripts" / name), *args],
                                cwd=PROJECT, env=env, stdout=log, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL, start_new_session=True)


def run(approval):
    authorization = read_json(approval)
    if authorization != {"approved": True, "cap_usd": 250, "hours": 10,
                         "pod_lease_excluded": True, "clean_evaluated_intermediate_native": True}:
        raise PermissionError("D-TAC response authorization differs from the approved stage")
    if not Path.cwd().is_relative_to("/workspace"):
        raise ValueError("Run this stage on the Pod")
    CONTROL.mkdir(parents=True, exist_ok=True)
    with (CONTROL / "queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (CONTROL / "stage.json").exists():
            raise ValueError("Retain the existing D-TAC response stage ledger")
        print("Waiting for complete D-TAC training and fixed-panel evaluations.", flush=True)
        await_predictor()
        prepare()
        eligible_cleanup()
        if shutil.disk_usage(ROOT).free < 275 * 2**30:
            raise RuntimeError("D-TAC response stage needs disk for two native checkpoints, exports and cache")
        previous = read_json(TAC / "launch/stage.json")
        started = time.time()
        stage = {
            "schema": 1, "scope": "humanlm-research-stage", "stage_id": STAGE_ID,
            "approved": True, "total_cap_usd": authorization["cap_usd"],
            "started_unix": started, "deadline_unix": started + authorization["hours"] * 3600,
            "max_api_requests": 50000, "pod_lease_excluded_from_cap": True,
            "storage_ceiling_usd": 8, "ledger_path": str(ROOT / "shared" / (STAGE_ID + "_total_budget.json")),
            "rate_state_path": previous["rate_state_path"],
            "evaluation_rate_state_path": previous["evaluation_rate_state_path"],
            "modal_volume_name": previous["modal_volume_name"],
            "evaluation_workers": 64, "evaluation_rpm": 600, "actions": {},
            "allowed_runs": [RUN_ID], "training_stop_ceiling_by_run": {RUN_ID: 200},
            "export_steps_by_run": {RUN_ID: STEPS[1:]},
        }
        write_json(CONTROL / "stage.json", stage)
        env = {**os.environ, "HUMANLM_COMPUTE_BACKEND": "runpod", "PYTHONPATH": str(PROJECT / "src"),
               "HUMANLM_RESEARCH_PROJECT": str(PROJECT), "HUMANLM_RESEARCH_CONTROL": str(CONTROL),
               "HUMANLM_RESEARCH_DATA": str(ROOT), "HUMANLM_RESPONSE_PREDICTOR_EVALUATION": str(TAC_EVAL),
               "HUMANLM_RESPONSE_ANALYSIS_HELPERS": str(TAC / "launch/analyze_jcn_endpoints.py"),
               "HUMANLM_RESPONSE_JORIG_EVALUATIONS": str(BASE.parent)}
        args = ("--control", str(CONTROL))
        cache = start_script("run_d_response_cache.py", env, *args)
        write_json(CONTROL / "cache-driver.json", {"pid": cache.pid})
        train = start_script("start_d_response_after_cache.py", env, *args)
        while not (CONTROL / "training-driver.json").is_file():
            if train.poll() is not None and train.returncode:
                raise RuntimeError("Inspect the original cache and freeze receipts")
            if time.time() >= stage["deadline_unix"]:
                raise TimeoutError("The responder training did not start before the stage deadline")
            time.sleep(10)
        evaluation = start_script("watch_d_response_endpoints.py", env, *args)
        analysis = start_script("analyze_d_response_endpoints.py", env)
        if evaluation.wait():
            raise RuntimeError("Inspect the original evaluation receipts")
        if analysis.wait():
            raise RuntimeError("Inspect the CPU analysis log")


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--approval", type=Path, required=True)
    run(arg.parse_args().approval)
