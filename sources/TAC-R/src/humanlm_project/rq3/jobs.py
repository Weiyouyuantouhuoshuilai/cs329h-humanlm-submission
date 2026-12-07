"""Small RQ3 job builders; execution remains in research_jobs, RunPod and Modal."""
import copy
from pathlib import Path, PurePosixPath
from ..io import read_json, read_jsonl, write_json, digest
from ..research_execution import pod_only
from ..conditioning_prompt import identity as prompt_identity
from .config import validate, GROUPS
from .cache import partial_cache, merge, routes


def response_panel(samples, variants, recipe, token_count):
    """One final-token panel for all compared checkpoints/bundles/responders."""
    from ..research_evaluation import requests_for
    ids=[s['sample_id'] for s in samples]
    if not ids or len(ids)!=len(set(ids)) or not variants:
        raise ValueError('Distinct samples and explicit comparison variants required')
    lengths={}
    for name,variant in variants.items():
        _,requests=requests_for(samples,variant['model'],split=variant.get('split','validation'),recipe=recipe,
            tasks=['response'],cache_records=variant.get('records'),expected_cache=variant.get('expected_cache'))
        lengths[name]={q['sample_id']:token_count(name,q['prompt']) for q in requests}
    keep=[sid for sid in ids if all(lengths[name][sid]<=5120 for name in variants)]
    return {'sample_ids':keep,'excluded_ids':[sid for sid in ids if sid not in keep],
            'total':len(ids),'eligible':len(keep),'lengths':lengths,'silent_truncation':False}


def training_plan(config, bindings, assets, *, resume_step=0, continuous=False):
    """Emit normal shared jobs, with exports before a later step can prune weights."""
    validate(config)
    s = config["science"]
    stop = config["execution"]["stop_step"]
    if type(resume_step) is not int or not 0 <= resume_step < stop:
        raise ValueError("Resume step must precede the requested execution stop")
    root = config["resources"]["storage_root"]
    run = root + "/runs/" + config["run_id"]
    frozen = run + "/frozen"
    exports = config["checkpoints"]["export_steps"]
    # A small first prefix provides actual training evidence; no full eval there.
    prefixes = sorted({5, stop, *exports})
    prefixes = [stop] if continuous else [n for n in prefixes if resume_step < n <= stop]
    all_prefixes = sorted({5, *exports, stop})
    all_prefixes = [n for n in all_prefixes if n <= s["horizon"]]
    base = {"project_root": bindings["project_root"], "recipe": assets["recipe"],
            "identity_manifest": assets["identity_manifest"], "identity_fix": s.get("identity_fix", False)}
    nodes = []
    def add(name, command, job):
        nodes.append({"id": name, "command": command, "job": job})
    if not resume_step:
        data = {**base, "samples_file": assets["train_samples"],
                "source_manifest_file": assets["train_source_manifest"],
                                "validation_samples_file": assets["validation_samples"],
                "validation_size": bindings["validation_size"],
                "active_tasks": s["active_tasks"], "conditioning": s["conditioning"],
                "output": str(PurePosixPath(bindings["train_file"]).parent)}
        if assets.get("training_eligibility_file"):
            data["eligibility_file"] = assets["training_eligibility_file"]
        if assets.get("weekend_training_manifest"):
            data["weekend_training_manifest"] = assets["weekend_training_manifest"]
        if assets.get("validation_eligibility_file"):
            data["validation_eligibility_file"] = assets["validation_eligibility_file"]
        if s["conditioning"]:
            for key in ('train_cache_file','validation_cache_file','train_expected_cache','validation_expected_cache'):
                if not assets.get(key):raise ValueError('Merge and bind expert caches first: '+key)
            data.update(cache_file=assets["train_cache_file"],
                        expected_cache=assets["train_expected_cache"],
                        validation_cache_file=assets["validation_cache_file"],
                        expected_validation_cache=assets["validation_expected_cache"])
        add("data", "prepare-training", data)
        freeze = {**base, "config": config, "bindings": bindings,
                  "training_manifest": data["output"] + "/manifest.json",
                  "checkpoints": all_prefixes, "output": frozen}
        if s["conditioning"]:
            freeze["cache_file"] = assets["train_cache_file"]
        add("freeze", "freeze-training", freeze)
        add("preflight", "preflight", {**base,
            "config_file": frozen + f"/config-stop-{prefixes[0]}.json",
            "bindings_file": frozen + "/bindings.json",
            "training_manifest": freeze["training_manifest"],
            "model_receipt": assets["model_receipt"],
            "checks_during_training": True,
            "output": run + "/preflight.json"})
    previous = resume_step
    for step in prefixes:
        job = {**base, "config_file": frozen + f"/config-stop-{step}.json",
               "bindings_file": frozen + "/bindings.json", "asset_receipt": run + "/preflight.json"}
        if previous:
            job.update(resume=run + f"/global_step_{previous}",
                       resume_receipt=run + "/latest_recovery_receipt.json")
        add(f"train-{step}", "train", job)
        if step in exports:
            add(f"export-{step}", "export", {**base, "config_file": job["config_file"],
                "bindings_file": job["bindings_file"], "step": step,
                "output": run + f"/export_step_{step}"})
        add(f'retain-{step}', 'rq3-retain', {**base,'run_dir':run,'world_size':len(config['resources']['gpu_ids']),
             'comparison_steps':exports,'output':run+f'/retention-after-{step}.json'})
        previous = step
    return {"experiment_family": "rq3", "run_id": config["run_id"],
            "formal_horizon": s["horizon"], "execution_stop": stop,
            "resume_step": resume_step, "nodes": nodes, "ordering": "sequential",
            "paid_execution_approved": False,
            "notes": ["Run existing research_jobs with each job; paid actions need stage authorization.",
                      "Weights/data/results stay remote. Export selected weights before continuing."]}


def evaluation_plan(*, project_root, recipe, identity_manifest, samples_file, model,
                    model_receipt, output, tasks, deadline_unix, cache_file=None,
                    expected_cache=None, eligibility_file=None, parent_eligibility_file=None,
                    split="validation", identity_fix=False):
    if not tasks or any(t not in (*GROUPS["E1"], *GROUPS["E2"], "response") for t in tasks):
        raise ValueError("Explicit supported evaluation tasks required")
    base = {"project_root": project_root, "recipe": recipe, "identity_manifest": identity_manifest, "identity_fix": identity_fix}
    prepare = {**base, "samples_file": samples_file, "model": model, "tasks": tasks,
               "split": split, "target": PurePosixPath(output).name,
               "output": output, "deadline_unix": deadline_unix}
    nodes = []
    if cache_file:
        if tasks != ["response"] or expected_cache is None:
            raise ValueError("Conditioned response needs the merged-cache metadata")
        panel = eligibility_file or output + "-eligibility.json"
        if not eligibility_file:
            job = {**base, "samples_file": samples_file, "cache_file": cache_file,
                   "expected_cache": expected_cache, "model": model, "split": split,
                   "target": prepare["target"], "output": panel}
            if parent_eligibility_file:
                job["parent_eligibility_file"] = parent_eligibility_file
            nodes.append({"command": "prepare-eval-eligibility", "job": job})
        prepare.update(cache_file=cache_file, expected_cache=expected_cache,
                       eligibility_file=panel, conditioning_prompt=prompt_identity())
    elif eligibility_file:
        prepare["eligibility_file"] = eligibility_file
    nodes.append({"command": "prepare-eval", "job": prepare})
    for command in ("submit", "collect", "score"):
        nodes.append({"command": command, "job": {**base, "directory": output,
                                                  "model_receipt": model_receipt}})
    return {"experiment_family": "rq3", "nodes": nodes, "paid_execution_approved": False,
            "baseline": "Reuse compatible H direct predictions and completed B; no automatic baseline rerun.",
            "comparison_panel": "Use a common final-token eligibility panel across compared bundles."}


def dispatch_free(command, job, auth=None):
    """Payload operations only on the existing remote host, never on local disks."""
    pod_only(job["project_root"])
    from ..identity_mode import set_identity_fix
    set_identity_fix(job.get("identity_fix", False))
    def path(name):
        p = Path(name)
        if not p.is_absolute() or not p.resolve().is_relative_to("/workspace"):
            raise ValueError("RQ3 payload paths must stay in remote /workspace")
        return p
    output = path(job["output"])
    if output.exists():
        raise FileExistsError("Never overwrite an existing research cache/result")
    def test_authorization(split):
        if split=='test':
            from ..research_execution import authorize
            if auth is None:raise PermissionError('Separate frozen-test authorization required')
            authorize(auth,action='prepare-test/'+job.get('target',output.stem),identity=digest(job))
    if command=='rq3-retain':
        from ..checkpoint_retention import prune_training_states
        result=prune_training_states(path(job['run_dir']),job['world_size'],job['comparison_steps'],keep=2)
        write_json(output,result)
        return result
    if command == "rq3-partial":
        directory = path(job["directory"])
        result = partial_cache(read_json(directory / "samples.json"), read_json(directory / "manifest.json"),
                               read_jsonl(directory / "generation_requests.jsonl"),
                               read_jsonl(directory / "generations.jsonl"), job["tasks"])
        test_authorization(result['split'])
        write_json(output, result)
        return {"partial_file": str(output), "sample_count": len(result["records"]),
                "failed_dimensions": len(result["failures"]), "sha256": result["sha256"]}
    if command == "rq3-merge":
        ids=read_json(path(job['sample_ids_file'])) if job.get('sample_ids_file') else None
        if isinstance(ids,dict):ids=ids['sample_ids']
        sources={name:read_json(path(p)) for name,p in job['sources'].items()}
        for source in sources.values():test_authorization(source['split'])
        result = merge(sources,
                       job.get("routing") or routes(job.get("mode", "full")),sample_ids=ids)
        write_json(output, result["records"])
        meta = {k: v for k, v in result.items() if k != "records"}
        write_json(output.with_suffix(".meta.json"), meta)
        return {"cache_file": str(output), "metadata_file": str(output.with_suffix('.meta.json')), **meta}
    if command == 'rq3-panel':
        test_authorization(job.get('split','validation'))
        from transformers import AutoTokenizer
        variants={};tokenizers={}
        for name,variant in job['variants'].items():
            variants[name]={'model':variant['model'],'split':job.get('split','validation')}
            model_path=str(path(variant['model']['path']))
            tokenizers[name]=AutoTokenizer.from_pretrained(model_path,local_files_only=True,trust_remote_code=False)
            if variant.get('cache_file'):
                meta=read_json(path(variant['cache_metadata']))
                variants[name].update(records=read_json(path(variant['cache_file'])),expected_cache=meta['expected_cache'])
        # Match ordinary preparation: configure the existing identity table first.
        from ..identity import configure_manifest
        configure_manifest(path(job['identity_manifest']))
        result=response_panel(read_json(path(job['samples_file'])),variants,path(job['recipe']),
                              lambda name,text:len(tokenizers[name].encode(text,add_special_tokens=False)))
        write_json(output,result)
        return result
    if command == "rq3-analyze":
        from .analysis import compare_responses, compare_direct
        from ..judge_profile import frozen_judges
        samples = read_json(path(job["samples_file"]))
        judge = frozen_judges()["evaluation"]
        def scores(filename):
            rows = read_jsonl(path(filename))
            if any(row.get('score_identity',{}).get('judge')!=judge for row in rows):
                raise ValueError('Pair scores produced by the same held-out Judge protocol')
            return rows
        if job["kind"] == "response":
            result = compare_responses(scores(job["new_scores"]), scores(job["baseline_scores"]), samples)
        elif job["kind"] == "direct":
            result = compare_direct({e: scores(job["expert_scores"][e]) for e in GROUPS}, scores(job["baseline_scores"]), samples)
        else:
            raise ValueError("Choose response or direct analysis")
        write_json(output, result)
        return result
    raise ValueError("Unknown RQ3 free payload command")
