"""Fail-closed patch for an isolated runtime copy, not an execution launcher."""
def patch_sampling_budget(source):
    anchor = '        metrics = {}\n        with simple_timer("generate_sequences", metrics):'
    if "# Explicit engine budget; retained-length slicing is insufficient." in source:
        raise ValueError("Budget patch already present")
    if source.count(anchor) != 1:
        raise ValueError("Agent-loop source changed; inspect before patching")
    patched=source.replace(anchor,
        '        # Explicit engine budget; retained-length slicing is insufficient.\n'
        '        sampling_params = {**sampling_params, "max_tokens": 1024}\n'+anchor,1)
    compile(patched,"<research-agent-budget>","exec")
    return patched


def build(destination, *, verl_source, recipe_checkout, profile="weekend-v8"):
    """Build from exact public checkouts. Only copies code, never model/data."""
    import json,hashlib,subprocess
    from pathlib import Path
    from .training_runtime import build as legacy_build,VERL_SHA
    recipe_checkout=Path(recipe_checkout).resolve()
    if not (recipe_checkout/".git").exists():raise ValueError("Explicit recipe checkout required")
    sha=subprocess.check_output(["git","-C",str(recipe_checkout),"rev-parse","HEAD"],text=True).strip()
    if sha != "6a7dbd3f143fc0a9af599ed7a458fc503341f846":raise ValueError("Recipe revision mismatch")
    dest=legacy_build(Path(destination).resolve(),verl_source=verl_source,recipe_source=recipe_checkout/"humanlm")
    from .training_baseline import WEEKEND, LEGACY
    if profile not in (WEEKEND, LEGACY):raise ValueError("Unknown runtime profile")
    agent=dest/"recipe/humanlm/humanlm_agent_loop.py"
    reward=dest/"recipe/humanlm/reward_function.py"
    if profile == LEGACY:
        agent.write_text(patch_sampling_budget(agent.read_text()))
        reward.write_text(patch_penalty_hook(reward.read_text()))
    # Weekend profile deliberately does not patch rollout cap, reward or DP actor.
    trainer=dest/"verl/trainer/ppo/ray_trainer.py"
    from .training_logging import patch_trainer_logging
    trainer.write_text(patch_trainer_logging(patch_health_guard(trainer.read_text())))
    tracking=dest/"verl/utils/tracking.py"
    tracking.write_text(patch_tracking_fallback(tracking.read_text()))
    receipt_path=dest/"project_overlay.json"
    receipt=json.loads(receipt_path.read_text())
    receipt.update(recipe_commit=sha,research_adapter=True,runtime_profile=profile,
                   engine_max_tokens=1024 if profile==LEGACY else None,
                   native_response_length=1024,penalty_hook=profile==LEGACY,
                   outer_reward_retries=10,dp_sync_patch=False)
    receipt["patched_sha256"][str(trainer.relative_to(dest))]=hashlib.sha256(trainer.read_bytes()).hexdigest()
    receipt["patched_sha256"][str(reward.relative_to(dest))]=hashlib.sha256(reward.read_bytes()).hexdigest()
    receipt["patched_sha256"][str(tracking.relative_to(dest))]=hashlib.sha256(tracking.read_bytes()).hexdigest()
    receipt["patched_sha256"][str(agent.relative_to(dest))]=hashlib.sha256(agent.read_bytes()).hexdigest()
    receipt_path.write_text(json.dumps(receipt,indent=2)+"\n")
    return dest


def compile_launch(config, bindings, *, resume=None):
    """Return argv/env templates without loading credentials or executing commands.

    bindings supplies only explicit filesystem/resource paths. The result is not
    spending authorization and requires full preflight before actual invocation.
    """
    import json,re
    from pathlib import PurePosixPath
    from .research import validate
    from .training_runtime import command
    from .io import digest
    result=validate(config);s=config["science"];r=config["resources"];run=config["run_id"]
    from .training_baseline import runtime_profile, WEEKEND
    selected_profile=runtime_profile(s)
    def path(key):
        value=bindings[key]
        p=PurePosixPath(value)
        if not p.is_absolute() or ".." in p.parts or not re.fullmatch(r"/[A-Za-z0-9_./-]+",value):
            raise ValueError("Unsafe explicit path: "+key)
        return str(p)
    runtime,project,model,train,val=(path(k) for k in ("runtime_root","project_root","model_path","train_file","val_file"))
    if not train.endswith('/train.parquet') or val.endswith('/train.parquet'):raise ValueError("Native split filename contract")
    if bindings.get("validation_size") not in (40,50,100,500,1177):raise ValueError("Explicit validation panel size required")
    root=r["storage_root"]
    if not re.fullmatch(r'/workspace/[A-Za-z0-9_./-]+',root) or '..' in PurePosixPath(root).parts:raise ValueError('Unsafe Pod storage root')
    out=root+'/runs/'+run
    ray_temp='/workspace/ray/'+digest(run)[:10]
    if resume is not None:
        p=PurePosixPath(resume)
        if '..' in p.parts or str(p.parent)!=out or not re.fullmatch(r'global_step_[1-9][0-9]*',p.name):raise ValueError("Cross-run restore forbidden")
    legacy={"run_id":run,"dataset_candidate":"research","seed":s["seed"],"initial_model_local":model,
            "schedule_horizon_steps":s["horizon"],"gpu_count":len(r["gpu_ids"]),
            "validation_filename":PurePosixPath(val).name,"validation_size":bindings['validation_size'],
            "max_actor_ckpt_to_keep":2,"wandb":{"mode":"online","project":"cs329h-humanlm"}}
    argv=command(legacy,remote_root=root,resume=resume)
    # The shell receives the actual visible physical list, not hardcoded 0..N.
    argv[2]=','.join(map(str,r['gpu_ids']))
    argv += [f"data.train_files={train}",f"data.val_files={val}"]
    joint_tac = config.get("experiment_family") == "rq4-jtac"
    if selected_profile == WEEKEND and (config["condition"] == "J-fix" or joint_tac):
        argv += ["data.custom_cls.path=./recipe/humanlm/state_dataset.py",
                 "data.custom_cls.name=StateDataset"]
    else:
        argv += [f"data.custom_cls.path={project}/src/humanlm_project/research_dataset.py",
                 "data.custom_cls.name=ResearchStateDataset",
                 "++data.research.active_tasks=["+",".join(s["active_tasks"])+"]",
                 "++data.research.conditioning="+str(s["conditioning"]).lower()]
    argv += ["data.truncation=error","trainer.val_before_train=False",
             "actor_rollout_ref.actor.optim.lr_warmup_steps=0",
             "actor_rollout_ref.actor.optim.lr_scheduler_type=constant",
             "trainer.resume_mode="+('resume_path' if resume else 'disable')]
    if selected_profile==WEEKEND:
        argv += ["actor_rollout_ref.actor.optim.lr_warmup_steps=-1",
                 "++reward_model.reward_kwargs.val_metrics.response.state_reward_on_response={weight:0.0,kwargs:{config_path:./recipe/humanlm/state_config/sebvgc.json,model:anthropic/claude-haiku-4-5,temperature:0}}"]
    if s.get("dpac"):
        from .rq4.pac import SETTINGS
        if s["dpac"] != SETTINGS or config["condition"] != "D-state":
            raise ValueError("Unexpected PAC run design")
        argv += ["data.dataloader_num_workers=0",
                 f"data.sampler.class_path={project}/src/humanlm_project/rq4/driver.py",
                 "data.sampler.class_name=PACSampler",
                 "++data.research.pac_bundle=" + path("pac_bundle")]
    if config.get("experiment_family") == "rq4-tac":
        from .rq4.tac.config import sampler_overrides
        argv += sampler_overrides(project, path("tac_manifest"))
    if joint_tac:
        from .rq4.jtac.config import sampler_overrides
        argv += sampler_overrides(project, path("tac_manifest"))
    if config['condition']=='Com-penalty':
        if s['penalty'] is None:raise ValueError('Select explicit penalty before compiling Com-penalty')
        from .research_penalty import validate_training_penalty
        validate_training_penalty(s['penalty'])
    ports=bindings['ray_ports']
    if set(ports)!={'head','node_manager','object_manager','dashboard','metrics','worker_min','worker_max'}:raise ValueError('Explicit Ray port allocation required')
    if any(type(v) is not int or not 1024<=v<=65535 for v in ports.values()):raise ValueError('Invalid Ray port')
    if len(set(ports.values()))!=len(ports) or ports['worker_min']>=ports['worker_max']:raise ValueError('Ray ports overlap/order')
    if any(ports['worker_min']<=v<=ports['worker_max'] for k,v in ports.items() if not k.startswith('worker_')):raise ValueError('Ray head ports overlap worker range')
    cpus=bindings['ray_cpus'];memory=bindings['object_store_bytes']
    if type(cpus) is not int or cpus<2 or type(memory) is not int or memory<1024**3:raise ValueError('Explicit CPU/object-store allocation required')
    ray_start=['ray','start','--head',f"--port={ports['head']}",f'--num-cpus={cpus}',f"--num-gpus={len(r['gpu_ids'])}",f'--object-store-memory={memory}',
      f'--temp-dir={ray_temp}','--include-dashboard=false',f"--node-manager-port={ports['node_manager']}",f"--object-manager-port={ports['object_manager']}",
      f"--dashboard-agent-listen-port={ports['dashboard']}",f"--metrics-export-port={ports['metrics']}",f"--min-worker-port={ports['worker_min']}",f"--max-worker-port={ports['worker_max']}"]
    argv += [f"++ray_kwargs.ray_init.address=127.0.0.1:{ports['head']}","ray_kwargs.ray_init.num_cpus=null"]
    if s.get('judge_protocol')=='humanlm-p0-gptoss120-medium-cerebras-fp16-json-v2':
        argv.extend(['trainer.save_freq=10','trainer.max_actor_ckpt_to_keep=1'])  # Parent22 + latest continuation remain recoverable.
    if 'checkpoint_frequency' in bindings:
        argv.extend([f"trainer.save_freq={int(bindings['checkpoint_frequency'])}",f"trainer.max_actor_ckpt_to_keep={int(bindings.get('checkpoint_keep',1))}"])
    env={"VLLM_PORT_ALLOCATOR_FILE":root+'/shared/vllm_port_counter.txt',"CUDA_VISIBLE_DEVICES":','.join(map(str,r['gpu_ids'])),"RAY_ADDRESS":f"127.0.0.1:{ports['head']}",
         "RAY_TMPDIR":ray_temp,"PYTHONPATH":':'.join([project+'/src',runtime,runtime+'/recipe',project+'/evaluation']),
         "CLUSTER_CONFIG":out+'/cluster_config.sh',"HUMANLM_RUN_DIR":out,"HUMANLM_RUN_ID":run,
         "HF_HOME":root+"/huggingface","HF_DATASETS_CACHE":root+"/datasets","HUGGINGFACE_HUB_CACHE":root+"/huggingface/hub",
         "VLLM_CACHE_ROOT":root+"/vllm","TORCHINDUCTOR_CACHE_DIR":root+"/torchinductor","XDG_CACHE_HOME":root+"/xdg",
         "HUMANLM_COMPUTE_BACKEND":"runpod","HUMANLM_EXECUTION_STOP":str(config['execution']['stop_step']),
         "HUMANLM_OFFICIAL_UTILS":runtime+'/recipe/humanlm/utils.py',
         "HUMANLM_JUDGES_CONFIG":project+'/configs/training_judges.json',
         "HUMANLM_API_LEDGER":root+'/shared/api_budget.json',"HUMANLM_API_RATE_STATE":root+'/shared/api_rate_state.json',
         "WANDB_PROJECT":"cs329h-humanlm","WANDB_RUN_ID":run,"WANDB_RESUME":"allow",
         "WANDB_DIR":out,"WANDB_DISABLE_CODE":"true","WANDB_LOG_MODEL":"false","WANDB_WATCH":"false"}
    if s['penalty'] is not None:env['HUMANLM_LENGTH_PENALTY_JSON']=json.dumps({'tasks':s['active_tasks'],'spec':s['penalty']},separators=(',',':'))
    # Shell config contains paths only; .env is loaded separately by project_environment.
    cluster=f"export ENV_FILE=/dev/null\nexport DATASET_DIR={root}/data\nexport MODEL_PATH={model}\nexport CACHE_DIR={root}/verl_cache\nexport OUTPUT_DIR={out}\n"
    return {**result,"argv":argv,"cwd":runtime,"environment_template":env,"cluster_config_contents":cluster,
            "ray_start_argv":ray_start,"config_sha256":digest(config),"bindings_sha256":digest(bindings),
            "authorization_identity":digest({"run_id":run,"science":s,"resources":r}),
            "required_runtime_inputs":["explicit paid stage authorization","shared API cap/request ceiling","monotonic deadline","project .env","verified data/model/cache assets","GPU preflight"]}


def resolve_launch(spec):
    """Capture the actual shell argv, then compose Hydra on CPU; no trainer import."""
    import os,sys,json,subprocess,tempfile
    from pathlib import Path
    from hydra import compose,initialize_config_dir
    from omegaconf import OmegaConf
    with tempfile.TemporaryDirectory() as tmp:
        folder=Path(tmp);capture=folder/"args.json";shim=folder/"python3"
        shim.write_text("#!"+sys.executable+"\nimport sys,json,os,subprocess\nfrom pathlib import Path\nif sys.argv[1:3]==['-m','verl.trainer.main_ppo']:Path(os.environ['HUMANLM_ARGS_CAPTURE']).write_text(json.dumps(sys.argv[3:]))\nelse:raise SystemExit(subprocess.call([sys.executable,*sys.argv[1:]]))\n")
        shim.chmod(0o700)
        cluster=folder/'cluster_config.sh';cluster.write_text(spec['cluster_config_contents'])
        env={**os.environ,**spec['environment_template'],'PATH':str(folder)+':'+os.environ['PATH'],
             'CLUSTER_CONFIG':str(cluster),'HUMANLM_ARGS_CAPTURE':str(capture)}
        subprocess.run(spec['argv'],cwd=spec['cwd'],env=env,stdout=subprocess.PIPE,stderr=subprocess.PIPE,check=True,text=True)
        overrides=json.loads(capture.read_text())
    with initialize_config_dir(config_dir=str(Path(spec['cwd'])/'verl/trainer/config'),version_base=None):
        resolved=OmegaConf.to_container(compose(config_name='ppo_trainer',overrides=overrides),resolve=True)
    return resolved


def validate_parallel_launches(specs, *, host_cpus, host_memory_bytes):
    """Static single-node allocation check; actual Ray/GPU visibility still needs probe."""
    gpus=set();ports=set();cpu_total=0;memory_total=0;ledgers=set();gates=set();runs=set()
    for spec in specs:
        env=spec['environment_template'];ids={int(v) for v in env['CUDA_VISIBLE_DEVICES'].split(',')}
        if gpus & ids:raise ValueError('Parallel GPU allocations overlap')
        gpus|=ids
        args={v.split('=',1)[0]:v.split('=',1)[1] for v in spec['ray_start_argv'] if '=' in v}
        used=set(range(int(args['--min-worker-port']),int(args['--max-worker-port'])+1))
        for name in ('--port','--node-manager-port','--object-manager-port','--dashboard-agent-listen-port','--metrics-export-port'):used.add(int(args[name]))
        if ports & used:raise ValueError('Parallel Ray ports overlap')
        ports|=used;cpu_total+=int(args['--num-cpus']);memory_total+=int(args['--object-store-memory'])
        ledgers.add(env['HUMANLM_API_LEDGER']);gates.add(env['HUMANLM_API_RATE_STATE'])
        if env['HUMANLM_RUN_DIR'] in runs:raise ValueError('Parallel runs share output directory')
        runs.add(env['HUMANLM_RUN_DIR'])
    if cpu_total>host_cpus or memory_total>host_memory_bytes:raise ValueError('CPU/object store overcommitted')
    if len(ledgers)!=1 or len(gates)!=1:raise ValueError('Parallel API ledger/rate gates must be shared')
    return {'static_allocation_valid':True,'gpu_ids':sorted(gpus),'ray_cpus':cpu_total,
            'object_store_bytes':memory_total,'cpu_worker_ram_not_measured':True,'gpu_validation':'pending'}


def patch_tracking_fallback(source):
    start=source.index('        if "tracking" in default_backend or "wandb" in default_backend:')
    end=source.index('        if "trackio" in default_backend:',start)
    block=source[start:end]
    if 'except Exception' in block:raise ValueError('Tracking fallback already patched')
    lines=block.rstrip().splitlines()
    new=lines[0]+'\n            try:\n'+'\n'.join('    '+line for line in lines[1:])+"\n            except Exception as exc:\n                print('W&B unavailable; console/JSONL logging continues:',type(exc).__name__)\n\n"
    result=source[:start]+new+source[end:]
    old='        for default_backend, logger_instance in self.logger.items():\n            if backend is None or default_backend in backend:\n                logger_instance.log(data=data, step=step)'
    new_log="        for default_backend, logger_instance in list(self.logger.items()):\n            if backend is None or default_backend in backend:\n                try:\n                    logger_instance.log(data=data, step=step)\n                except Exception as exc:\n                    if default_backend != 'wandb':raise\n                    print('W&B log failed; console/JSONL continues:',type(exc).__name__)\n                    self.logger.pop('wandb',None)"
    if result.count(old)!=1:raise ValueError('Tracking log anchor changed')
    result=result.replace(old,new_log,1)
    compile(result,'<tracking-fallback>','exec');return result


def patch_penalty_hook(source):
    anchor='            # constrain the minimum score to be a very small number, so we can use it for tracking in grpo prm '
    if source.count(anchor)!=1 or 'apply_native_length_penalty' in source:raise ValueError('Penalty hook source anchor mismatch')
    hook="            if self.split == 'train':\n                from humanlm_project.research_penalty import apply_native_length_penalty\n                scores = apply_native_length_penalty(scores, generation_fields, valid_mask, state_names, keys, global_step)\n\n"
    result=source.replace(anchor,hook+anchor,1);compile(result,'<native-penalty-hook>','exec');return result


def patch_health_guard(source):
    anchor='                            actor_output = self._update_actor(batch)'
    if source.count(anchor)!=1 or 'check_actor_health' in source:raise ValueError('Actor health hook source changed')
    result=source.replace(anchor,anchor+"\n                        from humanlm_project.training_monitor import check_actor_health\n                        check_actor_health(actor_output.meta_info['metrics'])",1)
    compile(result,'<health-before-save>','exec');return result
