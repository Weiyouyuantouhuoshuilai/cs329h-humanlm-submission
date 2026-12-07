"""The same J-orig V500, native response and six independently prompted states."""
import fcntl
import os
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean

from humanlm_project.io import canonical, digest, read_json, read_jsonl, write_json
from humanlm_project.judge_profile import frozen_judges, profile_identity
from humanlm_project.research_scoring import score_existing, score_jobs
from humanlm_project.rq4.j_pac7.launch import PANEL, evaluation_policy, load_prepared
from humanlm_project.rq4.j_pac7.runtime import ROOT, RUN_ID
from humanlm_project.rq4.j_pac7.sampling import ARMS, EVAL_STEPS


def _write_rows(path, rows):
    with path.with_suffix(".tmp").open("w") as stream:
        for row in rows:
            stream.write(canonical(row) + "\n")
    path.with_suffix(".tmp").replace(path)


def summary_for(jobs, accepted, manifest):
    names = {"response": "R", "response_states": "S", **{f"direct_{a}": "D" for a in ARMS[:-1]}}
    groups = defaultdict(dict)
    keys = set()
    for row in accepted:
        keys.add(row["score_key"])
        groups[names[row["metric"]], row["sample_id"]].update(row["scores"])
    dimensions = defaultdict(list)
    macro = defaultdict(list)
    for (metric, _), scores in groups.items():
        for arm, score in scores.items():
            dimensions[f"{metric}/{arm}"].append(score)
        if set(scores) == ({"response"} if metric == "R" else set(ARMS[:-1])):
            macro[metric].append(mean(scores.values()))
    aggregate = lambda v: {"mean": mean(v) if v else None, "n": len(v)}
    missing = [{"score_key": j["score_key"], "sample_id": j["sample"]["sample_id"], "metric": j["metric"]}
               for j in jobs if j["score_key"] not in keys]
    summary = {"requested": len(jobs), "accepted": len(keys), "missing": len(missing),
               "panel_n": manifest["sample_count"], "manifest_sha256": digest(manifest),
               "macro": {m: aggregate(macro[m]) for m in ("R", "S", "D")},
               "metrics": {m: aggregate(v) for m, v in dimensions.items()}}
    return summary, missing


def reuse_base(manifest, requests, samples, source, judge):
    """Reuse J-orig step-zero scores for matching requests and keep existing gaps."""
    from humanlm_project.research_evaluation import reusable_generations

    generations = reusable_generations(requests, read_jsonl(source / "generations.jsonl"))
    jobs = score_jobs(manifest, requests, generations, samples, judge)
    historical = {row["score_key"]: row for row in read_jsonl(source / "scores.jsonl")}
    accepted = []
    for job in jobs:
        row = historical.get(job["score_key"])
        if row is None:
            continue
        if row["score_identity"] != job["identity"] or row["status"] != "ok":
            raise ValueError("J0 scoring identity changed")
        accepted.append({**row, "source_manifest_sha256": row["manifest_sha256"],
                         "manifest_sha256": digest(manifest), "origin": "verified_j_orig0"})
    if not accepted or len(generations) != len(requests):
        raise ValueError("Cannot reuse the verified J-orig baseline")
    return generations, accepted, jobs


def score_panel(out, manifest, requests, generations, samples, judge, *, recipe, complete, workers=24):
    jobs = score_jobs(manifest, requests, generations, samples, judge)
    by_key = {row["cache_key"]: row for row in generations}
    by_id = {row["sample_id"]: row for row in samples}
    shards = out / f"score-shards-{workers}"

    def score_shard(number):
        req = requests[number::workers]
        if not req:
            return []
        panel = [by_id[sid] for sid in dict.fromkeys(q["sample_id"] for q in req)]
        generated = [by_key[row["cache_key"]] for row in req]
        sub = {**manifest, "requests_sha256": digest(req), "request_count": len(req),
               "sample_count": len(panel), "protocol": {**manifest["protocol"], "panel_sha256": digest(panel)}}
        folder = shards / str(number)
        score_existing(sub, req, generated, panel, judge, recipe=recipe, out=folder,
                       complete=complete, max_attempts=5)
        return [{**row, "source_shard_manifest_sha256": row["manifest_sha256"],
                 "manifest_sha256": digest(manifest)} for row in read_jsonl(folder / "scores.jsonl")]

    with ThreadPoolExecutor(max_workers=workers) as threads:
        accepted = [row for part in threads.map(score_shard, range(workers)) for row in part]
    return accepted, jobs


def endpoint(directory, approval, step):
    """Evaluate one authorized checkpoint under the frozen validation protocol."""
    from humanlm_project.credentials import load_project_env
    from humanlm_project.research_cloud import collect, production_backend, submit
    from humanlm_project.research_execution import authorize, pod_only, reserve_stage_fixed_costs
    from humanlm_project.research_jobs import prepare_eval
    from humanlm_project.research_runtime import compile_launch
    from humanlm_project.training_reward import complete

    if step not in EVAL_STEPS:
        raise ValueError("Use an agreed J-PAC-7 evaluation node")
    cfg, b, assets = load_prepared(directory)
    project = pod_only(b["project_root"])
    spec = compile_launch(cfg, b)
    auth = read_json(approval)
    authorize(auth, action=f"j-pac7-evaluation/{RUN_ID}", identity=digest(evaluation_policy(spec)))
    panel = read_json(assets["validation_samples"])
    if digest(panel) != PANEL or len(panel) != 500:
        raise ValueError("V500 differs from J-orig in content or order")
    root = Path(ROOT)
    label = f"JPAC7-{step}"
    target = root / "evaluations" / label
    target.parent.mkdir(parents=True, exist_ok=True)
    recipe = project / "external/humanlm/humanlm"
    base = Path(assets["base_eval"])
    with (target.parent / (label + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (target / "summary.json").is_file():
            return read_json(target / "summary.json")

        if step == 0:
            base_manifest = read_json(base / "manifest.json")
            model = base_manifest["model"]
            if any(model.get(k) != v for k,v in cfg["science"]["initial_model"].items()):
                raise ValueError("J0 archive model identity changed")
        else:
            run = root / "runs" / RUN_ID
            export = run / f"export_verification_step_{step}.json"
            if export.is_file():
                receipt = read_json(export)
            else:
                sys.path.insert(0, str(project/"scripts"))
                from checkpoint_export_protection import protected_export
                receipt = protected_export(cfg, b, auth, step, run / f"export_step_{step}")
            model = receipt["model"]
            if (model.get("step"), model.get("run_id"), model.get("source_science_sha256")) != (
                    step, RUN_ID, spec["science_sha256"]):
                raise ValueError("Only this run's exported checkpoint may be evaluated")

        if not target.exists():
            prepare_eval({"project_root": str(project), "identity_manifest": assets["identity_manifest"],
                          "identity_fix": False, "recipe": str(recipe), "samples_file": assets["validation_samples"],
                          "model": model, "split": "validation", "tasks": list(ARMS),
                          "target": label, "deadline_unix": auth["deadline_unix"], "output": str(target)}, auth)
        manifest = read_json(target / "manifest.json")
        protocol = manifest["protocol"]
        if (manifest["model"] != model or manifest["target"] != label or manifest["judges_sha256"] != profile_identity(project)
                or protocol["panel_sha256"] != PANEL or protocol["tasks"] != list(ARMS)
                or protocol["split"] != "validation" or manifest["request_count"] != 3500):
            raise ValueError("Prepared evaluation differs from the seven-task V500")
        requests = read_jsonl(target / "generation_requests.jsonl")
        judge = frozen_judges(project)["evaluation"]

        if step == 0:
            generations, accepted, jobs = reuse_base(manifest, requests, panel, base, judge)
            _write_rows(target / "generations.jsonl", generations)
        else:
            # The approved policy binds the run, checkpoint, panel and tasks above.
            auth = {**auth, "actions": {**auth["actions"], f"eval/{label}": digest(manifest),
                                       f"score/{label}": digest(manifest)}}
            reserve_stage_fixed_costs(auth)
            if not (target / "generation_result.json").is_file():
                backend = production_backend(project, auth, manifest)
                if not (target / "modal_call.json").is_file():
                    submit(target, auth, backend, model_receipt=receipt)
                while True:
                    state = collect(target, backend)["state"]
                    if state == "collected":
                        break
                    if state != "pending" or time.time() >= auth["deadline_unix"]:
                        raise RuntimeError(f"Modal generation did not finish within the stage: {state}")
                    time.sleep(15)
            load_project_env(project, required=("ANTHROPIC_API_KEY",))
            os.environ.update(HUMANLM_RUN_DIR=str(target), HUMANLM_API_LEDGER=auth["ledger_path"],
                              HUMANLM_GLOBAL_API_CAP=str(auth["total_cap_usd"]),
                              HUMANLM_GLOBAL_API_MAX_REQUESTS=str(auth["max_api_requests"]),
                              HUMANLM_API_RATE_STATE=str(root / "shared" / "eval_api_rate.json"),
                              HUMANLM_EVALUATION_DEADLINE_UNIX=str(auth["deadline_unix"]),
                              HUMANLM_EVALUATION_RPM=str(auth["evaluation_rpm"]),
                              HUMANLM_OFFICIAL_UTILS=str(recipe / "utils.py"))
            from humanlm_project.research_execution import authorize_evaluation
            authorize_evaluation(auth, manifest, kind="score")
            accepted, jobs = score_panel(target, manifest, requests, read_jsonl(target/"generations.jsonl"),
                                         panel, judge, recipe=recipe, complete=complete)

        result, missing = summary_for(jobs, accepted, manifest)
        if result["requested"] != 4000:
            raise ValueError("The seven-task panel must produce 4,000 scoring jobs")
        _write_rows(target / "scores.jsonl", accepted)
        write_json(target / "missing.json", missing)
        write_json(target / "summary.json", result)
        return result
