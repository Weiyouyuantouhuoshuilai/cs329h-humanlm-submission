"""Bounded CPU export/audit; no GPU, Judge calls or external publication."""
import json, subprocess, time
from pathlib import Path
import modal
if modal.is_local():
    from infra.modal_train import image
else:
    image=modal.Image.from_registry("verlai/verl@sha256:ca9db41d4cc3a4510685e55961062851273c862d7f6c3e9752bcb85dbe5e31d8")
volume=modal.Volume.from_name("cs329h-humanlm-training",create_if_missing=False,version=2)
app=modal.App("cs329h-humanlm-checkpoint-audit")
@app.function(image=image,cpu=8,memory=98304,timeout=600,startup_timeout=120,retries=0,max_containers=1,volumes={"/cache":volume})
def audit_checkpoint(cfg,step):
    import torch
    from humanlm_project.io import read_json,write_json
    from humanlm_project.checkpoint_retention import checkpoint_files,prune_training_states
    started=time.monotonic(); out=Path("/cache/runs")/cfg["run_id"]
    if read_json(out/"config.json")!=cfg:raise RuntimeError("Run config mismatch")
    if not 1<=step<=cfg["execution_stop_step"]:raise ValueError("Step outside run authorization")
    marker=out/"cpu_export_invocations.json"
    previous=read_json(marker) if marker.exists() else {"count":0}
    per_step=dict(previous.get("per_step",{}))
    if "step" in previous:per_step.setdefault(str(previous["step"]),previous["count"])
    retry_authorizations=previous.get("retry_authorizations",{})
    allowed=int(retry_authorizations.get(str(step),{}).get("max_attempts",1))
    if per_step.get(str(step),0)>=allowed:raise RuntimeError("Checkpoint export attempt bound reached; inspect first")
    per_step[str(step)]=per_step.get(str(step),0)+1
    write_json(marker,{"count":previous["count"]+1,"per_step":per_step,"retry_authorizations":retry_authorizations,"timeout_seconds":600,"previous":previous});volume.commit()
    checkpoint=out/f"global_step_{step}";actor=checkpoint/"actor"
    world=int(cfg["gpu_count"])
    expected=checkpoint_files(checkpoint,world)
    if not all(p.is_file() and p.stat().st_size>0 for p in expected):raise RuntimeError("Incomplete checkpoint; export blocked")
    extras=[]
    for rank in range(world):
        extra=torch.load(actor/f"extra_state_world_size_{world}_rank_{rank}.pt",map_location="cpu",weights_only=False)
        extras.append({"rank":rank,"rng_keys":sorted(extra.get("rng",{})),"scheduler":extra.get("lr_scheduler")})
    data=torch.load(checkpoint/"data.pt",map_location="cpu",weights_only=False)
    optimizer_counters={}
    for candidate in sorted({2,step}):
        optim_path=out/f"global_step_{candidate}"/f"actor/optim_world_size_{world}_rank_0.pt"
        if optim_path.exists():
            optim=torch.load(optim_path,map_location="cpu",weights_only=False,mmap=True)
            values=[float(state["step"].item()) for state in optim.get("state",{}).values() if "step" in state]
            optimizer_counters[str(candidate)]={"parameter_states":len(values),"minimum":min(values) if values else None,"maximum":max(values) if values else None}
            del optim
    sampler_audit={"status":"not_compared"}
    source=out/"global_step_2/data.pt"
    if step>2 and source.exists():
        import os
        from torchdata.stateful_dataloader import StatefulDataLoader
        from torchdata.stateful_dataloader.sampler import RandomSampler
        from omegaconf import OmegaConf
        from recipe.humanlm.state_dataset import StateDataset
        from humanlm_project.training_runtime import load_training_tokenizer
        from humanlm_project.io import digest
        os.chdir("/workspace/verl")
        resolved=read_json(out/"resolved_continuation.json");dc=resolved["data"]
        tokenizer=load_training_tokenizer(cfg["initial_model_local"],False,resolved["actor_rollout_ref"]["model"]["custom_chat_template"])
        dataset=StateDataset([dc["train_files"]],tokenizer,OmegaConf.create(dc))
        proxy=range(len(dataset));generator=torch.Generator().manual_seed(dc["seed"])
        loader=StatefulDataLoader(proxy,batch_size=dc["train_batch_size"],sampler=RandomSampler(proxy,generator=generator),num_workers=int(dc.get("dataloader_num_workers",8)),drop_last=True)
        loader.load_state_dict(torch.load(source,weights_only=False,map_location="cpu"));it=iter(loader)
        batches=[next(it).tolist() for _ in range(step-2)];after=loader.state_dict()
        def equal(a,b):
            if isinstance(a,torch.Tensor):return isinstance(b,torch.Tensor) and torch.equal(a,b)
            if isinstance(a,dict):return isinstance(b,dict) and a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
            if isinstance(a,(tuple,list)):return type(a)==type(b) and len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
            return a==b
        same=equal(after,data)
        sampler_audit={"status":"passed" if same else "mismatch","source_step":2,"target_step":step,"dataset_items":len(dataset),"replayed_batches":len(batches),"first_next_batch_indices_sha256":digest(batches[0]),"full_dataloader_state_equal":same,"scope":"Actual torchdata sampler replay and saved-state equivalence; not a claim of identical rollout/API randomness"}
    result={"step":step,"checkpoint_files":len(expected),"bytes":sum(p.stat().st_size for p in expected),
            "extra_states":extras,"dataloader_state":data,"optimizer_rank0_update_counters":optimizer_counters,"sampler_continuation_audit":sampler_audit,"export_status":"pending"}
    # The small dataloader dictionary is private; preserve tensors with torch, JSON only its structure.
    result["dataloader_state"]={k:str(v)[:2000] for k,v in data.items()}
    write_json(out/f"checkpoint_audit_step_{step}.json",result);volume.commit()
    target=out/f"export_step_{step}"
    cmd=["python","-m","verl.model_merger","merge","--backend","fsdp","--local_dir",str(actor),"--target_dir",str(target),"--use_cpu_initialization"]
    with (out/f"export_step_{step}.log").open("w") as log:
        proc=subprocess.Popen(cmd,cwd="/workspace/verl",stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
        for line in proc.stdout:log.write(line);log.flush();print(line,end="",flush=True)
        code=proc.wait()
    result.update(export_status="merged_pending_verification" if code==0 else "failed",seconds=time.monotonic()-started)
    write_json(out/f"checkpoint_audit_step_{step}.json",result);volume.commit()
    if code:raise RuntimeError("Official CPU merger failed; inspect export log before another attempt")
    # Verify export metadata and sampled changed weights before removing any comparison state.
    from safetensors import safe_open
    from transformers import AutoTokenizer
    from collections import defaultdict
    index=read_json(target/"model.safetensors.index.json")["weight_map"]
    base=Path(cfg["initial_model_local"]);base_index=read_json(base/"model.safetensors.index.json")["weight_map"]
    if set(index)!=set(base_index):raise RuntimeError("Export tensor names differ from base topology")
    by_file=defaultdict(set)
    for key,name in index.items():by_file[name].add(key)
    for name,keys in by_file.items():
        with safe_open(str(target/name),framework="pt",device="cpu") as f:
            if set(f.keys())!=keys:raise RuntimeError("Export shard/index header mismatch")
    resolved=read_json(out/"resolved_continuation.json")
    template=Path(resolved["actor_rollout_ref"]["model"]["custom_chat_template"]).read_text()
    if AutoTokenizer.from_pretrained(target,local_files_only=True).chat_template!=template:raise RuntimeError("Saved export template mismatch")
    deltas=[]
    for key in ("model.layers.0.input_layernorm.weight","model.layers.0.self_attn.q_proj.weight","model.layers.0.self_attn.k_proj.weight"):
        values=[]
        for folder,mapping in ((base,base_index),(target,index)):
            with safe_open(str(folder/mapping[key]),framework="pt",device="cpu") as f:values.append(f.get_tensor(key).float())
        change=(values[1]-values[0]).abs()
        deltas.append({"parameter":key,"changed":int((change!=0).sum()),"max_abs":float(change.max())})
    if not any(d["changed"] for d in deltas):raise RuntimeError("Exported sampled weights did not change")
    verification={"status":"passed","step":step,"world_size":world,"all_shard_headers_match_index":True,"template_matches_official":True,"sampled_parameter_deltas":deltas,"native_forward_performed":False,"scope":"Structural export and sampled parameter-delta checks only; this helper performs no native forward"}
    write_json(out/f"export_verification_step_{step}.json",verification)
    if cfg.get("comparison_steps"):
        result["retention"]=prune_training_states(out,world,cfg["comparison_steps"],keep=2)
    result.update(export_status="passed",export_verification=verification,seconds=time.monotonic()-started)
    write_json(out/f"checkpoint_audit_step_{step}.json",result);volume.commit()
    return result
@app.function(image=image,cpu=8,memory=65536,timeout=300,startup_timeout=120,retries=0,max_containers=1,volumes={"/cache":volume})
def verify_checkpoint_export(cfg,step,resolved):
    import torch
    from safetensors import safe_open
    from transformers import AutoModelForCausalLM,AutoTokenizer
    from omegaconf import OmegaConf
    from recipe.humanlm.state_dataset import StateDataset
    from humanlm_project.io import read_json,write_json
    import os
    os.chdir("/workspace/verl");started=time.monotonic();torch.set_num_threads(8)
    out=Path("/cache/runs")/cfg["run_id"]
    if read_json(out/"config.json")!=cfg:raise RuntimeError("Run config mismatch")
    if not 1<=step<=cfg["execution_stop_step"]:raise ValueError("Unauthorized step")
    if read_json(out/f"checkpoint_audit_step_{step}.json")["export_status"]!="passed":raise RuntimeError("Export not complete")
    marker=out/"cpu_verify_invocations.json"
    history=read_json(marker) if marker.exists() else {"count":0}
    if history["count"]>=3:raise RuntimeError("CPU verification three-attempt cap reached")
    write_json(marker,{"count":history["count"]+1,"step":step,"timeout_seconds":300,"previous":history,
        "retry_reason":({1:"Validation dataset is response-only",2:"Inspected exported template path-literal serialization; repaired metadata and verified input parity offline"}.get(history["count"]))});volume.commit()
    target=out/f"export_step_{step}";base=Path(cfg["initial_model_local"])
    indices=[read_json(folder/"model.safetensors.index.json")["weight_map"] for folder in (base,target)]
    delta=[]
    for key in ("model.layers.0.input_layernorm.weight","model.layers.0.self_attn.q_proj.weight","model.layers.0.self_attn.k_proj.weight"):
        values=[]
        for folder,index in zip((base,target),indices):
            with safe_open(str(folder/index[key]),framework="pt",device="cpu") as f:values.append(f.get_tensor(key).float())
        diff=(values[1]-values[0]).abs();delta.append({"parameter":key,"elements":diff.numel(),"changed":int((diff!=0).sum()),"max_abs":float(diff.max())})
    if not any(x["changed"] for x in delta):raise RuntimeError("Sampled exported weights show no change")
    write_json(out/f"export_weight_deltas_step_{step}.json",{"sampled_parameter_deltas":delta});volume.commit()
    tok=AutoTokenizer.from_pretrained(target,local_files_only=True)
    if tok.chat_template!=Path(resolved["actor_rollout_ref"]["model"]["custom_chat_template"]).read_text():raise RuntimeError("Exported template does not match official content")
    dataset=StateDataset(["/cache/data/opinion-50p/val.parquet"],tok,OmegaConf.create(resolved["data"]))
    # Official validation rows are response-only, not expanded into seven training tasks.
    row=dataset[0]
    if row["extra_info"]["state_name"]!="response":raise RuntimeError("Expected native validation response task")
    from humanlm_project.io import digest
    repair=read_json(out/"tokenizer_metadata_repair.json")
    if digest(row["raw_prompt_ids"])!=repair["expected_token_ids_sha256"]:raise RuntimeError("Native validation input IDs mismatch independent offline audit")
    ids=torch.tensor([row["raw_prompt_ids"]],dtype=torch.long)
    model=AutoModelForCausalLM.from_pretrained(target,local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation="sdpa").eval()
    with torch.no_grad():logits=model(input_ids=ids,attention_mask=torch.ones_like(ids),use_cache=False,logits_to_keep=1).logits[0,-1].float()
    if not torch.isfinite(logits).all():raise RuntimeError("Nonfinite exported model logits")
    result={"step":step,"status":"passed","device":"cpu","dtype":"bfloat16","input_tokens":ids.shape[-1],"finite_logits":True,
        "greedy_next_token_id":int(logits.argmax()),"sampled_parameter_deltas":delta,"seconds":time.monotonic()-started,
        "scope":"one native validation response prompt forward smoke; not full generation or alignment evaluation","test_read":False}
    write_json(out/f"export_verification_step_{step}.json",result);volume.commit();return result

@app.local_entrypoint()
def main(step:int,verify_export:bool=False):
    from humanlm_project.training_runtime import require_authorization
    from humanlm_project.io import read_json,write_json
    root=Path(__file__).resolve().parents[1]
    import os
    cfg=read_json(os.environ.get("HUMANLM_SCIENTIFIC_CONFIG",str(root/"configs/gate_a.json")))
    require_authorization(cfg,root/cfg["authorization_file"])
    if verify_export:
        result=verify_checkpoint_export.remote(cfg,step,read_json(root/cfg.get("preflight_dir","artifacts/training-bootstrap")/"resolved_config.json"))
        filename=f"export_verification_step_{step}.json"
    else:
        result=audit_checkpoint.remote(cfg,step);filename=f"checkpoint_audit_step_{step}.json"
    write_json(root/cfg.get("preflight_dir","artifacts/training-bootstrap")/filename,result)
    print(json.dumps({"step":step,"status":result.get("status",result.get("export_status")),"seconds":result["seconds"]}))
