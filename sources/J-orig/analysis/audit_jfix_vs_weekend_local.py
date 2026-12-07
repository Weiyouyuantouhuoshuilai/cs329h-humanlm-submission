"""Local-only comparison of archived J-orig and frozen J-fix. No network or model calls."""
import ast, copy, difflib, hashlib, json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT.parent / "cs329h-runpod"
FROZEN = ROOT / "research/closed_jcn_20261203/frozen_code"
NEW = FROZEN / "project"
CONTROL = ROOT / "research/closed_jcn_20261203/control"
OLD_RUNTIME = OLD / "artifacts/training-bootstrap/runtime-v8"
NEW_RUNTIME = FROZEN / "runtime_patches"

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def read(p):
    return json.loads(p.read_text())

def flatten(value, prefix=""):
    if not isinstance(value, dict):
        return {prefix: value}
    result = {}
    for key, child in value.items():
        result.update(flatten(child, prefix + "." + key if prefix else key))
    return result

def functions(path):
    return {node.name: node for node in ast.parse(path.read_text()).body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))}

def same_function(a, b, name):
    x, y = functions(a), functions(b)
    return name in x and name in y and ast.dump(x[name], include_attributes=False) == ast.dump(y[name], include_attributes=False)

def payload(path, config):
    node = functions(path)["payload"]
    ns = {"json": json}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), ns)
    return ns["payload"]("SAME LOCAL DIAGNOSTIC INPUT; NO API REQUEST", config)

def normalized_fit(path):
    tree = ast.parse(path.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "RayPPOTrainer")
    method = copy.deepcopy(next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "fit"))
    body = []
    for node in method.body:
        if isinstance(node, ast.Try) and not node.handlers:
            body.extend(node.body)
            body.extend(node.finalbody)
        else:
            body.append(node)
    method.body = body
    return ast.unparse(method).splitlines()

def main():
    output = ROOT / "research/audits/20261203-jfix-vs-weekend"
    output.mkdir(parents=True, exist_ok=True)
    old_config_path = OLD / "artifacts/runpod-bootstrap/resolved_config.json"
    new_config_path = CONTROL / "J-fix.resolved.json"
    old_config, new_config = read(old_config_path), read(new_config_path)
    a, z = flatten(old_config), flatten(new_config)
    differences = [{"key": key, "weekend": a.get(key, "<ABSENT>"), "Jfix": z.get(key, "<ABSENT>")}
                   for key in sorted(set(a) | set(z)) if a.get(key, "<ABSENT>") != z.get(key, "<ABSENT>")]
    files, changed = [], []
    for path in sorted(NEW_RUNTIME.rglob("*")):
        if not path.is_file() or path.name == "project_overlay.json":
            continue
        rel = path.relative_to(NEW_RUNTIME)
        previous = OLD_RUNTIME / rel
        item = {"path": str(rel), "old_present": previous.exists(), "new_sha256": sha(path)}
        if previous.exists():
            item.update(old_sha256=sha(previous), equal=previous.read_bytes() == path.read_bytes())
            if not item["equal"]:
                changed.append(str(rel))
                dest = output / "source_diffs" / (str(rel).replace("/", "__") + ".diff")
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text("\n".join(difflib.unified_diff(previous.read_text().splitlines(), path.read_text().splitlines(), fromfile=str(previous), tofile=str(path))) + "\n")
        files.append(item)
    assets = []
    for rel in ["assets/state_reward.txt", "assets/state_reward_on_response.txt", "assets/sebvgcr.json", "official_persona.py"]:
        p, q = OLD / "src/humanlm_project" / rel, NEW / "src/humanlm_project" / rel
        assets.append({"path": rel, "old_sha256": sha(p), "new_sha256": sha(q), "equal": p.read_bytes() == q.read_bytes()})
    reward_old, reward_new = OLD / "src/humanlm_project/training_reward.py", NEW / "src/humanlm_project/training_reward.py"
    function_checks = {name: same_function(reward_old, reward_new, name) for name in ["group_prompt", "parse_group", "_official_metric_call"]}
    old_request = payload(reward_old, read(OLD / "configs/training_judges.json")["training"])
    new_request = payload(reward_new, read(NEW / "configs/training_judges.json")["training"])
    normalized_requests = copy.deepcopy([old_request, new_request])
    for request in normalized_requests:
        request["provider"]["only"] = [x.lower() for x in request["provider"]["only"]]
    trainer = "verl/trainer/ppo/ray_trainer.py"
    fit_diff = list(difflib.unified_diff(normalized_fit(OLD_RUNTIME / trainer), normalized_fit(NEW_RUNTIME / trainer), n=2))
    (output / "normalized_trainer_fit.diff").write_text("\n".join(fit_diff) + "\n")
    evidence = {
        "scope": "Local archived files and frozen source; not a new live Pod inspection",
        "old_actual_resolved_config": {"path": str(old_config_path), "sha256": sha(old_config_path)},
        "new_saved_resolved_config": {"path": str(new_config_path), "sha256": sha(new_config_path)},
        "resolved_difference_count": len(differences), "resolved_differences": differences,
        "algorithm_config_equal": old_config["algorithm"] == new_config["algorithm"],
        "training_reward_config_equal": all(v == new_config["reward_model"]["reward_kwargs"].get(k) for k,v in old_config["reward_model"]["reward_kwargs"].items() if "val" not in k),
        "overlay_file_comparisons": files, "changed_overlay_files": changed,
        "asset_comparisons": assets, "function_ast_equality": function_checks,
        "old_training_request": old_request, "new_training_request": new_request,
        "request_equal_except_provider_selector_case": normalized_requests[0] == normalized_requests[1],
        "normalized_fit_diff_lines": len(fit_diff),
        "runtime_handoff_at28": read(CONTROL / "J-runtime-handoff.json"),
        "remaining_unknowns": [
            "Actual new training-row IDs/order and exact old-vs-new mapped rows: new Pod manifest not mirrored locally.",
            "Original fresh-model tensor identity versus current fresh-model tensor identity: revisions match in settings, local weights deliberately absent.",
            "Exact stochastic trajectory/RNG continuity across all restarts is not established by matching settings.",
            "Exact historical endpoint input identities and actual Judge return distribution are not proved by static source matching.",
            "Final J227/N7 recovery receipt hashes and shutdown status were not copied locally before user chose to stop Pod.",
            "No single cause of the J177 regression has been established."
        ],
        "new_model_calls": 0, "new_Judge_calls": 0, "Pod_calls": 0,
        "training_configs_modified": False
    }
    (output / "evidence.json").write_text(json.dumps(evidence, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"output": str(output), "resolved_differences": len(differences), "changed_runtime_files": changed,
                      "rubric_assets_equal": all(x["equal"] for x in assets), "request_equal_except_provider_case": normalized_requests[0] == normalized_requests[1],
                      "normalized_fit_diff_lines": len(fit_diff), "network_or_model_calls": 0}, indent=2))

if __name__ == "__main__":
    main()
