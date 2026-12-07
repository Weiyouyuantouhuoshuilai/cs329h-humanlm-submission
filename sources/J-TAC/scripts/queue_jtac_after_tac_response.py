#!/usr/bin/env python3
"""Queue the final J-TAC run on the Pod after the D-TAC response learner."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from statistics import mean

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))
from humanlm_project.io import digest, read_json, read_jsonl, write_json
from humanlm_project.rq4.jtac.config import RUN_ID, STEPS

ROOT = Path("/workspace/humanlm-cache/research")
TAC = ROOT / "d-tac-20261204"
RESPONDER = ROOT / "d-tac-response-20261205"
RESPONDER_RUN = RESPONDER / "runs/d-tac-response-q-native-20261205-v1"
EXPERTS = ROOT / "e-core200-v3"
JTAC = ROOT / "rq4-jtac-v1"
CONTROL = JTAC / "launch"
RUN = JTAC / "runs" / RUN_ID
BASELINES = Path("/workspace/restored-j-orig/evaluations")
STAGE_ID = "jtac_final_200"
MIN_FREE = 278 * 2**30


def await_responder():
    resp_stage = RESPONDER / "control/stage.json"
    while True:
        recovery = RESPONDER_RUN / "latest_recovery_receipt.json"
        evaluations = RESPONDER / "evaluations"
        intermediate_scores = [evaluations / f"Dresp{s}{part}" / "summary.json"
                               for s in STEPS[:-1] for part in "RD"]
        final_calls = [evaluations / f"Dresp200{part}" / "modal_call.json" for part in "RD"]
        if (recovery.exists() and read_json(recovery)["step"] == 200
                and all(p.exists() for p in intermediate_scores)
                and all(p.exists() and read_json(p).get("call_id") for p in final_calls)):
            return
        predecessor = resp_stage if resp_stage.exists() else TAC / "launch/stage.json"
        if time.time() >= read_json(predecessor)["deadline_unix"]:
            raise TimeoutError("The authorized predecessor did not complete")
        time.sleep(20)


def free_bytes():
    return shutil.disk_usage(JTAC).free


def release_approved_duplicates():
    from humanlm_project.credentials import load_project_env
    import modal

    if free_bytes() >= MIN_FREE:
        return
    load_project_env(PROJECT)
    profile = read_json(TAC / "launch/stage.json")
    volume = modal.Volume.from_name(profile["modal_volume_name"], create_if_missing=False)
    records = []
    custody = CONTROL / "storage-cleanup.json"

    def remove(path, parent, **detail):
        if not path.is_dir() or path.is_symlink() or path.resolve().parent != parent.resolve():
            raise ValueError("Refusing an unexpected cleanup path")
        before = free_bytes()
        shutil.rmtree(path)
        records.append({"path": str(path), "released_bytes": free_bytes() - before, **detail})
        write_json(custody, records)

    final = read_json(RESPONDER_RUN / "latest_recovery_receipt.json")
    if final["step"] == 200 and (RESPONDER_RUN / "global_step_200/data.pt").is_file():
        for step in (125, 175):
            old = RESPONDER_RUN / f"global_step_{step}"
            if not old.exists():
                continue
            export = read_json(RESPONDER_RUN / f"export_verification_step_{step}.json")
            if (export["status"] == "passed" and export["model"]["step"] == step
                    and Path(export["model"]["path"]).is_dir()):
                remove(old, RESPONDER_RUN, kind="completed intermediate optimizer state",
                       retained_inference=export["model"]["path"], retained_full_step=200)
    for run, panels, pattern in (
        (EXPERTS / "runs/rq3-e2-q0-core200-v3", EXPERTS / "endpoints/e2/evaluations", "E2_{step}"),
        (EXPERTS / "runs/rq3-responder-q0-core-v3", EXPERTS / "responder-preparation/endpoints/evaluations", "ERQ_{step}"),
        (ROOT / "rq4-tac-v1/runs/rq4-tac-q-native-v1", TAC / "endpoints/evaluations", "TAC_{step}"),
        (RESPONDER_RUN, RESPONDER / "evaluations", "Dresp{step}R"),
    ):
        for step in STEPS[1:-1]:
            if free_bytes() >= MIN_FREE:
                return
            directory = run / f"export_step_{step}"
            if not directory.is_dir() or not (panels / pattern.format(step=step) / "summary.json").exists():
                continue
            receipt = read_json(run / f"export_verification_step_{step}.json")
            if receipt["status"] != "passed" or Path(receipt["model"]["path"]) != directory:
                continue
            remote = "/" + str(directory.relative_to("/workspace/humanlm-cache"))
            try:
                with_meta = volume.listdir(remote, recursive=True)
                marker = json.loads(b"".join(volume.read_file(remote + "/.humanlm_export_identity.json")))
            except (FileNotFoundError, modal.exception.NotFoundError):
                continue
            wanted = {"model_identity": receipt["model_identity"], "files_sha256": digest(receipt["files"])}
            prefix = remote.strip("/") + "/"
            sizes = {row.path.lstrip("/")[len(prefix):]: row.size for row in with_meta
                     if row.path.lstrip("/").startswith(prefix)}
            if marker == wanted and all(sizes.get(name) == item["bytes"]
                                        for name, item in receipt["files"].items()):
                remove(directory, run, kind="verified duplicate export", retained_modal=remote)
    if free_bytes() < MIN_FREE:
        raise RuntimeError("Verified archive cleanup did not release enough disk for J-TAC")


def analyze(step, output):
    from humanlm_project.protocol import STATES
    from humanlm_project.research_analysis import paired_response_difference
    from humanlm_project.research_endpoint_analysis import score_vectors

    samples = read_json(output / "samples.json")
    labels = {"R": "R", "S": "S_mean", "D": "D_mean",
              **{f"{family}/{d}": f"{family}_{d}" for family in ("S", "D") for d in STATES}}
    rows = read_jsonl(output / "scores.jsonl")
    current = score_vectors(rows, samples)
    judge_ids = {digest(x["score_identity"]["judge"]) for x in rows}

    def project(table, metric):
        return [{"sample_id": sid, "status": "ok", "metric": "response", "scores": {"response": row[metric]}}
                for sid, row in table.items() if metric in row]

    measures = {label: [row[metric] for row in current.values() if metric in row]
                for label, metric in labels.items()}
    result = {"step": step, "panel_n": len(samples),
              "means": {label: {"mean": mean(values), "n": len(values)} for label, values in measures.items()},
              "judge_protocol_digests": sorted(judge_ids), "paired": {}}
    for name, folder in (
        ("J0", BASELINES / "Jorig0"),
        ("J-orig", BASELINES / f"Jorig{step}"),
        ("D-TAC predictor", TAC / "endpoints/evaluations" / f"TAC_{step}"),
    ):
        if read_json(folder / "samples.json") != samples:
            raise ValueError("The comparison panel differs from J-orig")
        controls = read_jsonl(folder / "scores.jsonl")
        if {digest(x["score_identity"]["judge"]) for x in controls} != judge_ids:
            raise ValueError("The comparison judge protocol differs from J-TAC")
        base = score_vectors(controls, samples)
        result["paired"][name] = {
            label: paired_response_difference(project(current, metric), project(base, metric), samples)
            for label, metric in labels.items()
        }
    write_json(JTAC / "analysis" / f"JTAC{step}_paired.json", result)


def follow_endpoints(proc, env, stage):
    from humanlm_project.rq4.jtac.evaluation import export_endpoint, prepare_endpoint
    sys.path.insert(0, str(CONTROL))
    from jcn_common import generate, setup
    setup()

    def endpoint(step):
        output = RUN / "evaluations" / f"JTAC{step}"
        if not (output / "summary.json").exists():
            if (output / "manifest.json").exists():
                receipt = read_json(RUN / f"export_verification_step_{step}.json")
            else:
                receipt = export_endpoint(CONTROL, step, CONTROL / "stage.json")
                prepare_endpoint(CONTROL, step, deadline_unix=stage["deadline_unix"])
            generate(output, receipt)
            with (CONTROL / f"JTAC{step}-scoring.log").open("a") as log:
                subprocess.run([sys.executable, str(CONTROL / "jcn_common.py"), "score", str(output)],
                               env=env, cwd=PROJECT, stdout=log, stderr=subprocess.STDOUT, check=True)
        if not (JTAC / "analysis" / f"JTAC{step}_paired.json").exists():
            analyze(step, output)
        print(f"JTAC{step} evaluation and paired analysis complete.", flush=True)

    marker = RUN / "latest_checkpointed_iteration.txt"
    waiting = list(STEPS[1:])
    active = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        while waiting or active:
            if proc.poll() not in (None, 0):
                raise RuntimeError("J-TAC trainer exited before a successful native completion")
            if time.time() >= stage["deadline_unix"]:
                raise TimeoutError("J-TAC stage deadline reached")
            committed = int(marker.read_text().strip()) if marker.exists() else 0
            while waiting and waiting[0] <= committed:
                active.append(pool.submit(endpoint, waiting.pop(0)))
            for work in active[:]:
                if work.done():
                    work.result()
                    active.remove(work)
            time.sleep(5)
    if proc.wait() != 0 or read_json(RUN / "latest_recovery_receipt.json")["step"] != 200:
        raise RuntimeError("J-TAC final native recovery is incomplete")


def main(approval):
    from humanlm_project.research_execution import pod_only
    pod_only(PROJECT)
    user = read_json(approval)
    if user != {"approved": True, "cap_usd": 200, "hours": 8, "lease_excluded": True}:
        raise PermissionError("J-TAC requires its separately approved budget")
    with (CONTROL / "queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (CONTROL / "stage.json").exists():
            raise FileExistsError("Retain the existing J-TAC ledger")
        print("Waiting for D-TAC response step-200 recovery, completed intermediate scores and submitted final Modal calls.", flush=True)
        await_responder()
        release_approved_duplicates()
        previous = read_json(TAC / "launch/stage.json")
        identity = read_json(CONTROL / "launch.json")["authorization_identity"]
        started = time.time()
        stage = {
            "schema": 1, "scope": "humanlm-research-stage", "approved": True, "stage_id": STAGE_ID,
            "total_cap_usd": user["cap_usd"], "started_unix": started,
            "deadline_unix": started + user["hours"] * 3600, "pod_lease_excluded_from_cap": True,
            "ledger_path": str(JTAC / "shared" / (STAGE_ID + "_total_budget.json")),
            "max_api_requests": 55000, "storage_ceiling_usd": 6,
            "rate_state_path": previous["rate_state_path"],
            "evaluation_rate_state_path": previous["evaluation_rate_state_path"],
            "modal_volume_name": previous["modal_volume_name"], "evaluation_workers": 64, "evaluation_rpm": 600,
            "allowed_runs": [RUN_ID], "training_stop_ceiling_by_run": {RUN_ID: 200},
            "export_steps_by_run": {RUN_ID: list(STEPS[1:])},
            "actions": {f"{action}/{RUN_ID}": identity for action in ("preflight", "train", "export")},
        }
        write_json(CONTROL / "stage.json", stage)
        env = {**os.environ, "PYTHONPATH": str(PROJECT / "src"), "HUMANLM_COMPUTE_BACKEND": "runpod",
               "HUMANLM_RESEARCH_PROJECT": str(PROJECT), "HUMANLM_RESEARCH_CONTROL": str(CONTROL),
               "HUMANLM_RESEARCH_DATA": str(JTAC)}
        os.environ.update(env)
        args = [sys.executable, "-u", str(PROJECT / "research/experiments/rq4/jtac/entry.py"), "run",
                "--directory", str(CONTROL), "--authorization", str(CONTROL / "stage.json")]
        with (CONTROL / "training.log").open("a") as log:
            proc = subprocess.Popen(args, env=env, cwd=PROJECT, stdin=subprocess.DEVNULL,
                                    stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        write_json(CONTROL / "training-pid.json", {"pid": proc.pid})
        follow_endpoints(proc, env, stage)


def follow_existing():
    class ExistingTrainer:
        def __init__(self, pid):
            self.pid = pid

        def poll(self):
            cmdline = Path(f"/proc/{self.pid}/cmdline")
            if cmdline.exists() and b"jtac/entry.py" in cmdline.read_bytes():
                return None
            proof = RUN / "latest_recovery_receipt.json"
            return 0 if proof.exists() and read_json(proof)["step"] == 200 else 1

        def wait(self):
            while self.poll() is None:
                time.sleep(3)
            return self.poll()

    with (CONTROL / "queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        stage = read_json(CONTROL / "stage.json")
        env = {**os.environ, "PYTHONPATH": str(PROJECT / "src"), "HUMANLM_COMPUTE_BACKEND": "runpod",
               "HUMANLM_RESEARCH_PROJECT": str(PROJECT), "HUMANLM_RESEARCH_CONTROL": str(CONTROL),
               "HUMANLM_RESEARCH_DATA": str(JTAC)}
        os.environ.update(env)
        print("Attached to existing J-TAC trainer and stage ledger.", flush=True)
        follow_endpoints(ExistingTrainer(read_json(CONTROL / "training-pid.json")["pid"]), env, stage)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--approval", type=Path)
    mode.add_argument("--follow-existing", action="store_true")
    args = parser.parse_args()
    if args.follow_existing:
        follow_existing()
    else:
        main(args.approval)
