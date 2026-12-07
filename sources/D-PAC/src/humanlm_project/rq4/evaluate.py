"""Existing V500 generation and native Haiku scoring for the RQ4 endpoints."""
import argparse
import fcntl
import json
import os
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean

from humanlm_project.io import digest, read_json, read_jsonl, write_json
from humanlm_project.rq4.pac import ARMS, EVAL_STEPS

H = {"repository": "snap-stanford/humanlm-opinion",
     "revision": "4065187f3747cd1730d8fdd6a0b065b687cf3d72"}
PANEL = "2597e3c7dabc4c1bda7a16023a278a3d627937f032e00786a1492c3ce8243111"


def evaluation_policy(spec):
    from humanlm_project.rq4.launch import RUN_ID
    policy = {"run": RUN_ID, "science_sha256": spec["science_sha256"],
              "direct_steps": list(EVAL_STEPS[1:]), "panel_sha256": PANEL,
              "conditioned_model": H, "control": "d-state-q-native-20261204-v1"}
    return {
        "rq4_evaluation": policy,
        "export_steps_by_run": {RUN_ID: list(EVAL_STEPS[1:])},
        "actions": {
            **{f"{kind}/{RUN_ID}": spec["authorization_identity"] for kind in ("train", "preflight", "export")},
            "rq4-evaluation/" + RUN_ID: digest(policy),
            "model/" + H["repository"]: digest(H),
        },
    }


def _read_context(directory, authorization):
    from humanlm_project.research_execution import authorize, pod_only
    from humanlm_project.research_runtime import compile_launch
    from humanlm_project.rq4.launch import RUN_ID, ROOT

    cfg, b, assets = (read_json(directory / (v + ".json")) for v in ("config", "bindings", "assets"))
    if cfg["run_id"] != RUN_ID or cfg["resources"]["storage_root"] != ROOT:
        raise ValueError("Expected the isolated D-PAC run")
    project = pod_only(b["project_root"])
    auth = read_json(authorization)
    policy = evaluation_policy(compile_launch(cfg, b))["rq4_evaluation"]
    authorize(auth, action="rq4-evaluation/" + RUN_ID, identity=digest(policy))
    if digest(read_json(assets["validation_samples"])) != PANEL:
        raise ValueError("D-PAC evaluation panel differs from D-S V500")
    root = Path(ROOT)
    auth["rate_state_path"] = str(root / "shared" / "evaluation_rate.json")
    return cfg, b, assets, auth, project, root


def _make_eval(ctx, label, model, tasks, **kwargs):
    from humanlm_project.research_jobs import prepare_eval
    _, _, assets, auth, project, root = ctx
    directory = root / "evaluations" / label
    recipe = project / "external/humanlm/humanlm"
    job = {"project_root": str(project), "identity_manifest": assets["identity_manifest"],
           "identity_fix": False, "recipe": str(recipe), "samples_file": assets["validation_samples"],
           "model": model, "split": "validation", "tasks": list(tasks), "target": label,
           "deadline_unix": auth["deadline_unix"], "output": str(directory), **kwargs}
    if not (directory / "manifest.json").exists():
        prepare_eval(job, auth)
    m = read_json(directory / "manifest.json")
    if (m["target"] != label or m["model"] != model or m["protocol"]["tasks"] != list(tasks)
            or m["protocol"]["split"] != "validation" or m["panel_source_count"] != 500):
        raise ValueError("Existing evaluation differs from the approved endpoint")
    eligibility = read_json(kwargs["eligibility_file"]) if "eligibility_file" in kwargs else None
    if ((eligibility is None and m["protocol"]["panel_sha256"] != PANEL)
            or m["input_eligibility_sha256"] != (digest(eligibility) if eligibility else None)):
        raise ValueError("Evaluation panel or eligibility changed")
    stage = dict(auth, actions={**auth["actions"], "eval/" + label: digest(m), "score/" + label: digest(m)},
                 evaluation_compute_ceiling_by_target={label: 6.0})
    return directory, recipe, stage


def _evaluate(ctx, directory, recipe, auth, model_receipt):
    from humanlm_project.research_cloud import production_backend, submit, collect
    from humanlm_project.research_execution import authorize_evaluation

    manifest = read_json(directory / "manifest.json")
    with (directory / "evaluation.writer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        authorize_evaluation(auth, manifest, kind="score")
        if not (directory / "generation_result.json").exists():
            backend = production_backend(ctx[4], auth, manifest)
            if not (directory / "modal_call.json").exists():
                submit(directory, auth, backend, model_receipt=model_receipt)
            while collect(directory, backend).get("state") == "pending":
                if time.time() >= auth["deadline_unix"]:
                    raise RuntimeError("Stage deadline reached; Modal call receipt retained")
                time.sleep(15)
        return _score(directory, recipe, ctx[4], auth)


def _score(directory, recipe, project, auth, *, reused=None):
    from humanlm_project.credentials import load_project_env
    from humanlm_project.judge_profile import frozen_judges
    from humanlm_project.research_scoring import score_existing
    from humanlm_project.training_reward import complete

    manifest = read_json(directory / "manifest.json")
    req = read_jsonl(directory / "generation_requests.jsonl")
    generated = read_jsonl(directory / "generations.jsonl")
    rows = {g["cache_key"]: g for g in generated}
    if len(generated) != len(rows):
        raise ValueError("Duplicate generation keys")
    if digest(req) != manifest["requests_sha256"] or set(rows) != {q["cache_key"] for q in req}:
        raise ValueError("Cannot score an incomplete or changed generation set")
    samples = read_json(directory / "samples.json")
    judge = frozen_judges(project)["evaluation"]
    if reused is None:
        load_project_env(project, required=("ANTHROPIC_API_KEY",))
        os.environ.update(
            HUMANLM_RUN_DIR=str(directory), HUMANLM_API_LEDGER=auth["ledger_path"],
            HUMANLM_GLOBAL_API_CAP=str(auth["total_cap_usd"]),
            HUMANLM_GLOBAL_API_MAX_REQUESTS=str(auth["max_api_requests"]),
            HUMANLM_API_RATE_STATE=auth["rate_state_path"],
            HUMANLM_EVALUATION_DEADLINE_UNIX=str(auth["deadline_unix"]),
            HUMANLM_EVALUATION_RPM=str(auth["evaluation_rpm"]), HUMANLM_OFFICIAL_UTILS=str(recipe / "utils.py"),
        )
    workers = 24 if reused is None else 1
    shard_root = directory / "score-shards"

    def work(i):
        subset = req[i::workers]
        selected = {q["sample_id"] for q in subset}
        panel = [s for s in samples if s["sample_id"] in selected]
        shard = dict(manifest, request_count=len(subset), requests_sha256=digest(subset),
                     sample_count=len(panel))
        folder = shard_root / str(i)

        def client(*args):
            if reused is not None:
                raise ValueError("J0 reuse cannot call a Judge")
            return complete(*args)

        score_existing(shard, subset, [rows[q["cache_key"]] for q in subset], panel, judge,
                       recipe=recipe, out=folder, complete=client,
                       max_attempts=5 if reused is None else 1, reusable_scores=reused or ())
        return read_jsonl(folder / "scores.jsonl"), read_json(folder / "missing.json")

    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(work, range(workers)))
    scores = [{**row, "manifest_sha256": digest(manifest)} for accepted, _ in results for row in accepted]
    missing = [row for _, absent in results for row in absent]
    (directory / "scores.jsonl").write_text("".join(json.dumps(row) + "\n" for row in scores))
    write_json(directory / "missing.json", missing)
    values = defaultdict(list)
    for row in scores:
        for dim, score in row["scores"].items():
            values[(row["metric"], dim)].append(score)
    metrics = {f"{m}/{d}": {"mean": mean(v), "n": len(v)} for (m, d), v in values.items()}
    requested = len(req) * (2 if manifest["protocol"]["tasks"] == ["response"] else 1)
    summary = {"accepted": len(scores), "requested": requested, "missing": requested - len(scores),
               "metrics": metrics, "panel_n": len(samples), "manifest_sha256": digest(manifest)}
    write_json(directory / "summary.json", summary)
    return summary


def direct(ctx, step):
    from humanlm_project.research_evaluation import reusable_generations

    cfg, bindings, assets, auth, project, root = ctx
    if step == 0:
        source = Path(assets["base_eval"])
        m = read_json(source / "manifest.json")
        if any(m["model"].get(k) != v for k, v in cfg["science"]["initial_model"].items()):
            raise ValueError("J0 model differs from the approved initialization")
        directory, recipe, stage = _make_eval(ctx, "DPAC0", m["model"], ARMS)
        req = read_jsonl(directory / "generation_requests.jsonl")
        rows = reusable_generations(req, read_jsonl(source / "generations.jsonl"))
        if len(rows) != len(req):
            raise ValueError("J0 generation fingerprint differs; no automatic rerun")
        (directory / "generations.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        return _score(directory, recipe, project, stage, reused=read_jsonl(source / "scores.jsonl"))
    if step not in EVAL_STEPS[1:]:
        raise ValueError("Use an approved nonzero direct-evaluation step")
    base = root / "runs" / cfg["run_id"]
    receipt_file = base / f"export_verification_step_{step}.json"
    if not receipt_file.exists():
        sys.path.insert(0, str(project / "scripts"))
        from checkpoint_export_protection import protected_export
        receipt = protected_export(cfg, bindings, auth, step, base / f"export_step_{step}")
    else:
        receipt = read_json(receipt_file)
    directory, recipe, stage = _make_eval(ctx, f"DPAC{step}", receipt["model"], ARMS)
    return _evaluate(ctx, directory, recipe, stage, receipt)


def _state_cache(source):
    from humanlm_project.research_data import build_state_cache
    from humanlm_project.research_evaluation import request_protocol_identity

    m = read_json(source / "manifest.json")
    if m["protocol"]["panel_sha256"] != PANEL or not (source / "summary.json").exists():
        raise ValueError("Endpoint must have completed the same V500 evaluation")
    protocol = {"prompt_sha256": request_protocol_identity(m["protocol"]), "decoding": m["decoding"],
                "parser": m["protocol"]["native_parser_sha256"]}
    model = m["model"]
    cache, coverage = build_state_cache(
        read_json(source / "samples.json"), read_jsonl(source / "generation_requests.jsonl"),
        read_jsonl(source / "generations.jsonl"), split="validation", predictor=model,
        expected_protocol=protocol, manifest=m,
    )
    return cache, coverage, {"predictor": model, **protocol}


def conditioned(ctx, h_path, h_receipt, *, fallback=False):
    from humanlm_project.conditioning_prompt import identity
    from humanlm_project.research_adapters import common_eligible
    from humanlm_project.research_evaluation import requests_for
    from transformers import AutoTokenizer

    _, _, assets, auth, project, root = ctx
    h_path = Path(h_path).resolve()
    if not h_path.is_relative_to("/workspace/humanlm-cache"):
        raise ValueError("Official H weights must be on the Pod")
    h_model = {**H, "path": str(h_path)}
    receipt = read_json(h_receipt)
    if receipt["model_identity"] != digest(h_model) or receipt.get("model") != H:
        raise ValueError("Official H receipt differs from the frozen model")
    control = Path(assets["base_eval"]).parents[2] / "d-native-20261204/evaluations"
    steps = (200,) if not fallback else reversed(EVAL_STEPS[1:])
    step = next((i for i in steps if all((p / "summary.json").exists()
                for p in (control / f"Dstate{i}", root / "evaluations" / f"DPAC{i}"))), None)
    if step is None:
        raise ValueError("No agreed complete matching checkpoint. Use --fallback only once training has ended.")
    inputs = {label: _state_cache(source) for label, source in (
        ("DS", control / f"Dstate{step}"), ("DPAC", root / "evaluations" / f"DPAC{step}"),
    )}
    shared = set(inputs["DS"][0]).intersection(inputs["DPAC"][0])
    samples = [x for x in read_json(assets["validation_samples"]) if x["sample_id"] in shared]
    recipe = project / "external/humanlm/humanlm"
    tokenizer = AutoTokenizer.from_pretrained(h_path, local_files_only=True, trust_remote_code=False)
    prompts = {}
    for label, (cache, _, expected) in inputs.items():
        _, requests = requests_for(samples, h_model, split="validation", recipe=recipe, tasks=["response"],
                                   cache_records=cache, expected_cache=expected)
        prompts[label] = {q["sample_id"]: q["prompt"] for q in requests}
    eligibility = common_eligible(prompts, lambda text: len(tokenizer.encode(text, add_special_tokens=False)))
    if not eligibility["sample_ids"]:
        raise ValueError("No eligible shared endpoint samples")
    output = root / "conditioned" / str(step)
    eligibility_file = output / "eligibility.json"
    write_json(eligibility_file, eligibility)
    for label, (cache, coverage, expected) in inputs.items():
        cache_file = output / f"{label}.json"
        write_json(cache_file, cache)
        write_json(output / f"{label}.coverage.json", coverage)
        directory, recipe, stage = _make_eval(
            ctx, f"H-{label}{step}", h_model, ("response",), cache_file=str(cache_file),
            expected_cache=expected, eligibility_file=str(eligibility_file),
            conditioning_prompt=identity(),
        )
        _evaluate(ctx, directory, recipe, stage, receipt)
    def extract(label):
        rows = read_jsonl(root / "evaluations" / f"H-{label}{step}" / "scores.jsonl")
        return {(r["sample_id"], r["metric"], dim): score for r in rows for dim, score in r["scores"].items()}
    ds, pac = extract("DS"), extract("DPAC")
    comparisons = defaultdict(list)
    for key in ds.keys() & pac.keys():
        comparisons["/".join(key[1:])].append(pac[key] - ds[key])
    summary = {"step": step, "same_H": H, "pairable_panel": len(eligibility["sample_ids"]),
               "delta_DPAC_minus_DS": {k: {"mean": mean(v), "paired_n": len(v)} for k, v in comparisons.items()}}
    write_json(output / "paired_summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--authorization", type=Path, required=True)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("direct").add_argument("step", type=int, choices=EVAL_STEPS)
    h = sub.add_parser("conditioned")
    h.add_argument("--h-path", required=True)
    h.add_argument("--h-receipt", required=True)
    h.add_argument("--fallback", action="store_true")
    a = parser.parse_args()
    ctx = _read_context(a.directory, a.authorization)
    if a.action == "direct":
        result = direct(ctx, a.step)
    else:
        result = conditioned(ctx, a.h_path, a.h_receipt, fallback=a.fallback)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
