"""Per-expert state records and a six-state merger, independent of RQ2 workflows."""
import copy
import sys
from pathlib import Path
from ..io import digest
from ..protocol import STATES
from ..research_evaluation import input_identity, request_protocol_identity, reusable_generations
from ..research_adapters import cache_identity, verified_bundle
from .config import GROUPS


def partial_cache(samples, manifest, requests, generations, tasks):
    """Verify saved generations and pack the selected expert dimensions by sample."""
    evaluation=Path(__file__).resolve().parents[3]/'evaluation'
    if str(evaluation) not in sys.path:sys.path.insert(0,str(evaluation))
    from rq1_direct import parse_state
    if not tasks or len(tasks)!=len(set(tasks)) or any(t not in STATES for t in tasks):
        raise ValueError("Choose distinct state dimensions")
    tasks = [t for t in STATES if t in tasks]
    if not tasks or any(t not in manifest["protocol"]["tasks"] for t in tasks):
        raise ValueError("Requested assigned dimensions are absent from the generation manifest")
    if digest(requests) != manifest["requests_sha256"] or len(requests) != manifest["request_count"]:
        raise ValueError("Generation request manifest mismatch")
    if digest(manifest["model"]) != manifest["model_identity"]:
        raise ValueError("Generation model identity mismatch")
    by_id = {s["sample_id"]: s for s in samples}
    if len(by_id) != len(samples) or digest(samples) != manifest["protocol"]["panel_sha256"]:
        raise ValueError("Wrong or duplicate source samples")
    protocol = {"prompt_sha256": request_protocol_identity(manifest["protocol"]),
                "decoding": manifest["decoding"], "parser": manifest["protocol"]["native_parser_sha256"]}
    pairs = {}
    for q in requests:
        sid, task = q["sample_id"], q["task"]
        if sid not in by_id or q["input_sha256"] != input_identity(by_id[sid]):
            raise ValueError("Generation input identity differs from sample")
        if q["model_identity"] != manifest["model_identity"] or q["protocol_hash"] != protocol["prompt_sha256"]:
            raise ValueError("Generation model or prompt protocol mismatch")
        if task in tasks:
            if (sid, task) in pairs:
                raise ValueError("Duplicate sample/dimension request")
            pairs[sid, task] = q
    if set(pairs) != {(sid, task) for sid in by_id for task in tasks}:
        raise ValueError("Incomplete assigned-dimension requests")
    # Reuse the shared raw-hash and request identity checks; no generation call.
    checked = {g["cache_key"]: g for g in reusable_generations(requests, generations)}
    records, failures = {}, []
    for sid, sample in by_id.items():
        states, fields = {}, {}
        for task in tasks:
            q = pairs[sid, task]
            g = checked.get(q["cache_key"])
            value = g.get("parsed", {}).get("value") if g else None
            if not isinstance(value, str) or not value.strip():
                failures.append({"sample_id": sid, "dimension": task,
                                 "reason": "missing_or_invalid_state"})
                continue
            if parse_state(g['raw_generation'],task)['value']!=value:
                raise ValueError('Cached state text differs from the native raw-output parser')
            states[task] = value
            fields[task] = {"model": copy.deepcopy(manifest["model"]),
                           "generation_key": q["cache_key"], "generation_sha256": g["generation_sha256"],
                           "input_sha256": q["input_sha256"], "protocol_sha256": q["protocol_hash"],
                           "raw_output": g["raw_generation"], "parsed_state": value,
                           "parse_status": "ok", "finish_reason": g.get("finish_reason"),
                           "word_count": len(value.split()), "token_count": g.get("output_tokens")}
        records[sid] = {"input_sha256": input_identity(sample), "states": states, "fields": fields}
    result = {"schema": 1, "split": manifest["protocol"]["split"], "tasks": tasks,
              "predictor": {k:copy.deepcopy(v) for k,v in manifest['model'].items() if k!='path'}, "protocol": protocol,
              "sample_ids": list(by_id), "records": records, "failures": failures}
    result["sha256"] = digest(result)
    return result


def verify_partial(partial):
    """Check the stored content checksum and explicit data split."""
    if partial.get("sha256") != digest({k: v for k, v in partial.items() if k != "sha256"}):
        raise ValueError("Partial cache checksum mismatch")
    if partial["split"] not in ("train", "validation", "test"):
        raise ValueError("Explicit cache split required")
    return partial


def routes(mode="full"):
    """Return the expert or H assigned to each state dimension for the selected mode."""
    if mode not in ("full", "original", "lite-G1", "lite-G2"):
        raise ValueError("Unknown state substitution")
    return {task: ("E1" if task in GROUPS["E1"] else "E2")
            if mode == "full" or (mode == "lite-G1" and task in GROUPS["E1"]) or
               (mode == "lite-G2" and task in GROUPS["E2"]) else "H" for task in STATES}


def subset(partial, sample_ids):
    """Explicit nested panel selection permits reuse of an existing H V500 cache."""
    verify_partial(partial)
    if not sample_ids or len(set(sample_ids))!=len(sample_ids) or not set(sample_ids)<=set(partial['sample_ids']):
        raise ValueError('Nested panel must use distinct existing sample IDs')
    result=copy.deepcopy(partial)
    result.update(sample_ids=list(sample_ids), records={sid:result['records'][sid] for sid in sample_ids},
                  failures=[x for x in result['failures'] if x['sample_id'] in sample_ids],
                  parent_sha256=partial['sha256'])
    result['sha256']=digest({k:v for k,v in result.items() if k!='sha256'})
    return result


def merge(sources, routing=None, *, sample_ids=None):
    """Return shared-format records plus metadata; never fill a missing field with H."""
    routing = routing or routes()
    if set(routing) != set(STATES):
        raise ValueError("Route each of the six dimensions exactly once")
    used = {name: subset(sources[name],sample_ids) if sample_ids is not None else verify_partial(sources[name])
            for name in sorted(set(routing.values()))}
    first = next(iter(used.values()))
    ids, split, protocol = first["sample_ids"], first["split"], first["protocol"]
    for p in used.values():
        if p["split"] != split or set(p["sample_ids"]) != set(ids) or p["protocol"] != protocol:
            raise ValueError("Cross-split/sample/generation-protocol state merge")
    for task, label in routing.items():
        if task not in used[label]["tasks"]:
            raise ValueError("Expert does not supply its routed dimension")
    dimensions={t:copy.deepcopy(used[routing[t]]['predictor']) for t in STATES}
    # Preserve the original H cache/request identity for E0/B reuse. Paths locate
    # weights; revisions/export hashes identify them. Mixed experts keep six IDs.
    predictor = (copy.deepcopy(next(iter(dimensions.values())))
                 if len({digest(v) for v in dimensions.values()})==1
                 else {'kind':'dimension_routed','dimensions':dimensions})
    expected = {"predictor": predictor, **copy.deepcopy(protocol)}
    records, missing = {}, []
    for sid in ids:
        rows = [p["records"][sid] for p in used.values()]
        if len({row["input_sha256"] for row in rows}) != 1:
            raise ValueError("Same sample ID has different persona/context inputs")
        absent = [t for t in STATES if t not in used[routing[t]]["records"][sid]["states"]]
        if absent:
            missing.append({"sample_id": sid, "dimensions": absent})
            continue
        states = {t: used[routing[t]]["records"][sid]["states"][t] for t in STATES}
        identity = cache_identity(split=split, sample_id=sid, input_sha256=rows[0]["input_sha256"], **expected)
        record = {"identity": identity, "cache_key": digest(identity), "states": states,
                  "status": "ok", "bundle_sha256": digest(states),
                  "provenance": {t: copy.deepcopy(used[routing[t]]["records"][sid]["fields"][t]) for t in STATES}}
        verified_bundle(record, identity)
        records[sid] = record
    return {"records": records, "expected_cache": expected,
            "routing": dict(routing), "source_sha256": {n: p["sha256"] for n, p in used.items()},
            "coverage": {"requested": len(ids), "complete": len(records), "missing": missing},
            "records_sha256": digest(records)}
