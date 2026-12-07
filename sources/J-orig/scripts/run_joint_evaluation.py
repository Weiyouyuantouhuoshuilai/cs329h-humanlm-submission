"""Explicit fixed-scope evaluation CLI. Default prints a plan without paid calls."""
import argparse,json,os,sys,time,uuid,subprocess
from datetime import datetime,timezone
from pathlib import Path
import modal
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'evaluation'))
from humanlm_project.credentials import load_project_env
from humanlm_project.io import read_json,write_json,append_jsonl,digest
from humanlm_project.training_runtime import require_authorization
from humanlm_project.inference import requests_for
from humanlm_project.budget import Ledger,BudgetExceeded
from joint_runtime import score,summarize,read_jsonl

p=argparse.ArgumentParser();p.add_argument('--compute-backend',choices=['modal','runpod'],default='modal');p.add_argument('--config',default='configs/opinion_joint.proposed.json');p.add_argument('--target',required=True);p.add_argument('--execute',action='store_true');p.add_argument('--prepare-only',action='store_true');p.add_argument('--generate',action='store_true');p.add_argument('--score',action='store_true');p.add_argument('--summarize',action='store_true');p.add_argument('--judge-backend',choices=['openrouter','anthropic']);args=p.parse_args()
cfg=read_json(ROOT/args.config);protocol=read_json(ROOT/cfg['evaluation_protocol'])
cache_root='/workspace/humanlm-cache' if args.compute_backend=='runpod' else '/cache'
allowed=['base_step0','released_anchor',*[f'checkpoint_{n}' for n in cfg['comparison_steps']],'paper_test']
if args.target not in allowed:raise ValueError('Target outside frozen evaluation scope')
if digest(protocol)!=cfg['evaluation_protocol_sha256']:raise RuntimeError('Evaluation protocol changed')
target=args.target
transport_file=ROOT/cfg['preflight_dir']/'evaluation_transport.json'
backend=args.judge_backend or (read_json(transport_file)['backend'] if transport_file.exists() else 'openrouter')
if backend=='anthropic' and not read_json(ROOT/cfg['preflight_dir']/'anthropic_throughput_preflight.json').get('passed'):raise RuntimeError('Direct Anthropic throughput preflight has not passed')
if not args.execute and not args.summarize:
    print(json.dumps({'target':target,'rows':3364 if target=='paper_test' else 500,'paid_execution':False,'expected_gpu_count':1,'score_on_cpu':True}));sys.exit(0)
require_authorization(cfg,ROOT/cfg['authorization_file'])
load_project_env(ROOT,required=(('MODAL_TOKEN_ID','MODAL_TOKEN_SECRET') if args.compute_backend=='modal' else ())+('ANTHROPIC_API_KEY' if backend=='anthropic' else 'OPENROUTER_API_KEY',))
clock=read_json(ROOT/cfg['preflight_dir']/'execution_clock.json')
if (datetime.now(timezone.utc)-datetime.fromisoformat(clock['first_authorized_execution_utc'])).total_seconds()>86400:raise RuntimeError('Authorized24h elapsed cap exceeded')
if args.compute_backend=='runpod':
    from humanlm_project.runpod_runtime import LocalVolume
    volume=LocalVolume()
    os.environ['HUMANLM_COMPUTE_BACKEND']='runpod'
    os.environ['HUMANLM_CACHE_ROOT']=cache_root
else:volume=modal.Volume.from_name('cs329h-humanlm-training',create_if_missing=False,version=2)
parent=f"/runs/{cfg['run_id']}"
def remote_json(path):return json.loads(b''.join(volume.read_file(path)))
base=ROOT/cfg['preflight_dir'];out=base/'evaluations'/target;out.mkdir(parents=True,exist_ok=True)
if target=='paper_test':
    from paper_native import require_alignment
    paper_alignment=require_alignment()
    authorization=read_json(ROOT/read_json(ROOT/cfg['paper_test_protocol'])['test_authorization_file'])
    if authorization.get('approved') is not True or authorization['parent_config_sha256']!=digest(cfg):raise RuntimeError('Missing exact Paper test authorization')
    if int(b''.join(volume.read_file(parent+'/latest_checkpointed_iteration.txt')).decode())<276:raise RuntimeError('Paper test waits for completed276-step training')
    step=175
else:step=int(target.split('_')[-1]) if target.startswith('checkpoint_') else None
if step is not None:
    verification=remote_json(parent+f'/export_verification_step_{step}.json')
    if verification.get('status')!='passed':raise RuntimeError('Checkpoint export is not verified')
    model={'kind':'export','step':step,'path':cache_root+parent+f'/export_step_{step}','verification_sha256':digest(verification)}
else:
    known=protocol['diagnostics'][0 if target=='base_step0' else 2]
    model={'kind':'huggingface','repository':known['repository'],'revision':known['revision'],'path':cfg['initial_model_local'] if target=='base_step0' else '/cache/models/released-humanlm-opinion'}
if target=='paper_test':
    sample_file=out/'samples.json'
    if not sample_file.exists():
        from huggingface_hub import hf_hub_download
        import pyarrow.parquet as pq
        path=hf_hub_download(cfg['dataset_repository'],'data/test-00000-of-00001.parquet',repo_type='dataset',revision=cfg['dataset_revision'])
        rows=pq.read_table(path).to_pylist();samples=[]
        for i,row in enumerate(rows):
            rh=digest(row);sid=digest({'revision':cfg['dataset_revision'],'split':'test','row_index':i,'row_hash':rh})
            samples.append({'sample_id':sid,'source_row':i,'row_hash':rh,**row})
        if len(samples)!=3364:raise RuntimeError('Test row count differs from frozen metadata')
        write_json(sample_file,samples)
    samples=read_json(sample_file)
else:
    samples=read_json(ROOT/'data/validation_panel_500.json')
    if digest(samples)!=cfg['validation_panel_sha256']:raise RuntimeError('Fixed validation panel changed')
d=protocol['decoding']
generation={'temperature':d['temperature'],'top_p':d['top_p'],'top_k':d['top_k'],'response_max_new_tokens':d['max_new_tokens'],'state_max_new_tokens':d['max_new_tokens'],'no_repeat_ngram_size':4,'seed':d['seed'],'max_prompt_tokens':5120}
identity=digest({'model':model,'parent_config_sha256':digest(cfg)})
request_cfg={'model':{'repository':model.get('repository','modal-export/'+cfg['run_id']+'/'+str(step)),'revision':model.get('revision',identity)},'generation':generation}
requests=requests_for(samples,request_cfg,tasks=['response'])
if target=='paper_test':
    from paper_native import align_requests
    requests=align_requests(requests,samples)
manifest={'target':target,'parent_run_id':cfg['run_id'],'parent_config_sha256':digest(cfg),'evaluation_protocol_sha256':digest(protocol),'sample_count':len(samples),'sample_ids':[s['sample_id'] for s in samples],'panel_identity':digest([s['sample_id'] for s in samples]),'model':model,'model_identity':identity,'checkpoint_step':step,'decoding':d,'requests_sha256':digest(requests),'request_keys':[q['cache_key'] for q in requests],'api_cap_usd':60 if target=='paper_test' else 10,'api_attempt_cap':13456 if target=='paper_test' else 2000,'judge_sha256':digest(protocol['judge'])}
if target=='paper_test':manifest['paper_native_alignment_sha256']=digest(paper_alignment)
if (out/'manifest.json').exists() and read_json(out/'manifest.json')!=manifest:raise RuntimeError('Evaluation target identity collision')
write_json(out/'manifest.json',manifest)
request_file=out/'generation_requests.jsonl';request_file.write_text(''.join(json.dumps(row,ensure_ascii=False)+'\n' for row in requests))
if args.prepare_only:
    if args.generate or args.score or args.summarize:raise ValueError('prepare-only cannot execute generation or scoring')
    print(json.dumps({'prepared':True,'target':target,'records':len(samples),'paid_calls':0}));sys.exit(0)
if args.generate:
    remote_path=parent+'/evaluations/'+target
    try:
        prior=remote_json(remote_path+'/manifest.json')
        if prior!=manifest:raise RuntimeError('Remote evaluation identity collision')
    except (FileNotFoundError,modal.exception.NotFoundError):
        with volume.batch_upload() as batch:
            batch.put_file(out/'manifest.json',remote_path+'/manifest.json')
            batch.put_file(request_file,remote_path+'/generation_requests.jsonl')
    result_path=out/'remote_generation_result.json'
    if result_path.exists() and read_json(result_path).get('records')==len(samples):raise RuntimeError('Generation already complete; use cached outputs')
    if args.compute_backend=='runpod':
        # Same leased machine; no Modal invocation or additional per-function GPU reservation.
        # Generate after trainer exits so the single-card vLLM worker cannot compete with FSDP.
        import fcntl
        with Path(cache_root+parent+'/trainer.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            worker_env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',HUMANLM_COMPUTE_BACKEND='runpod')
            code=subprocess.run([sys.executable,'scripts/runpod.py','generate','--target',target],cwd=ROOT,env=worker_env).returncode
    else:
        seconds=(7200 if target=='paper_test' else 1800)+180
        reserve=seconds*2.5/3600
        ledger=Ledger(base/'evaluation_gpu_budget.json',limit=25,reserve=0)
        attempt='eval-gpu-'+uuid.uuid4().hex;ledger.reserve_cost(attempt,reserve,'gpu')
        append_jsonl(base/'evaluation_gpu_attempts.jsonl',{'attempt_id':attempt,'target':target,'seconds_reserved':seconds,'usd_reserved':reserve,'started_unix':time.time()})
        os.environ['HUMANLM_SCIENTIFIC_CONFIG']=str((ROOT/args.config).resolve())
        code=subprocess.run([sys.executable,'scripts/modal_cli.py','run','--detach','infra/modal_evaluation.py','--target',target],cwd=ROOT).returncode
    for name in ['generations.jsonl','generation_result.json','gpu_samples.csv','no_repeat_runtime.jsonl']:
        try:(out/name).write_bytes(b''.join(volume.read_file(remote_path+'/'+name)))
        except (FileNotFoundError,modal.exception.NotFoundError):pass
    # Keep the reservation until authoritative billing reconciliation, including startup/failures.
    if code:raise RuntimeError('Generation failed; inspect artifacts and account for reservation before retry')
    if args.compute_backend=='runpod':
        generated=read_json(out/'generation_result.json')
        write_json(result_path,generated)
        if generated.get('records')!=len(samples):raise RuntimeError('Generation incomplete; preserve cache and inspect before scoring')
if args.score:
    os.environ['HUMANLM_EVALUATION_DEADLINE_UNIX']=str(datetime.fromisoformat(clock['first_authorized_execution_utc']).timestamp()+86400)
    import fcntl
    with (out/'score.writer.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        result=score(ROOT,cfg,manifest,samples,backend)
    import wandb
    from humanlm_project.wandb_support import verify_private_project
    entity=cfg['wandb']['entity'];project=cfg['wandb']['project'];verify_private_project(wandb,entity,project)
    os.environ.update(WANDB_BASE_URL='https://api.wandb.ai',WANDB_MODE='online',WANDB_DISABLE_CODE='true',WANDB_LOG_MODEL='false')
    run=wandb.init(entity=entity,project=project,id=cfg['run_id']+'-eval-'+target+('-anthropic' if backend=='anthropic' else ''),name=target,job_type='fixed-panel-evaluation',resume='allow',dir=str(out),config={'parent_run_id':cfg['run_id'],'target':target,'checkpoint_step':step,'panel_identity':manifest['panel_identity'],'sample_count':len(samples),'model_identity':identity,'judge_backend':backend,'scoring_parser':'pinned_official_shared','judge_snapshot':'claude-haiku-4-5-20251001','max_paid_attempts':5},settings=wandb.Settings(init_timeout=20,disable_code=True,disable_git=True,console='off'))
    metrics={'validation/checkpoint_step':step if step is not None else (0 if target=='base_step0' else 175),'validation/coverage':min(v['count'] for v in result['metrics'].values())/len(samples)}
    metrics.update({'validation/'+name:v['mean'] for name,v in result['metrics'].items() if v['mean'] is not None})
    run.log(metrics);result['wandb_url']=run.url;run.finish();write_json(out/('summary.anthropic.json' if backend=='anthropic' else 'summary.json'),result)
    print(json.dumps(result,ensure_ascii=False))
if args.summarize:print(json.dumps(summarize(ROOT,cfg,manifest,samples,backend),ensure_ascii=False))
