"""Checkpoint export + asynchronous Modal inference and local CPU scoring. No training restart."""
import ast,datetime,fcntl,json,os,shutil,subprocess,sys,time,traceback
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'src'),str(ROOT/'evaluation'),str(ROOT/'scripts')]
from humanlm_project.io import read_json,write_json,append_jsonl,digest
from humanlm_project.credentials import project_environment
from humanlm_project.training_runtime import require_authorization
from humanlm_project.runpod_runtime import LocalVolume
from humanlm_project.budget import Ledger
from continuation_eval import prepare,summarize
from joint_runtime import read_jsonl
from continue_opinion import costs
cfg=read_json(ROOT/'configs/continuation/opinion_550.json');require_authorization(cfg,ROOT/cfg['authorization_file'])
RUN=Path('/workspace/humanlm-cache/runs')/cfg['run_id'];BASE=ROOT/cfg['preflight_dir'];env=project_environment(ROOT,required=('MODAL_TOKEN_ID','MODAL_TOKEN_SECRET','ANTHROPIC_API_KEY'));env.update(PATH='/workspace/humanlm-env/bin:'+env.get('PATH',''),PYTHONPATH=':'.join([str(ROOT),str(ROOT/'src'),str(ROOT/'evaluation')]),HUMANLM_SCIENTIFIC_CONFIG=str(ROOT/'configs/continuation/opinion_550.json'));os.environ.update(env)
import modal
from infra.modal_continuation import app,volume,generate_existing
clock=read_json(RUN/'stage_clock.json');deadline=clock['first_execution_unix']+10*3600;budget=Ledger(BASE/'evaluation_gpu_budget.json',limit=100,reserve=0)
def guard():
 total=costs(cfg)
 if time.time()>deadline-120 or total>=1245 or total-clock['prior_total_upper_usd']>=645:raise RuntimeError('Stage time/aggregate budget guard; preserve checkpoint and evaluation caches')
def event(name,**more):
 z={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'event':name,'total_upper_usd':costs(cfg),**more};append_jsonl(BASE/'events.jsonl',z);print(json.dumps(z),flush=True)
def export(step):
 proof=RUN/f'export_verification_step_{step}.json'
 if proof.exists():assert read_json(proof)['status']=='passed';return
 pin=RUN/'.eval-staging'/str(step)/'actor';pin.mkdir(parents=True,exist_ok=True);actor=RUN/f'global_step_{step}'/'actor'
 for source in actor.glob('model_world_size_8_rank_*.pt'):
  target=pin/source.name
  if not target.exists():os.link(source,target)
 for source in actor.glob('*.json'):shutil.copy2(source,pin/source.name)
 shutil.copytree(actor/'huggingface',pin/'huggingface',dirs_exist_ok=True)
 # Reuse the audited CPU merger and structural verification; retention is owned by the child run.
 text=(ROOT/'infra/modal_checkpoint.py').read_text().replace('/cache','/workspace/humanlm-cache').replace('if cfg.get("comparison_steps"):','if False:')
 node=next(n for n in ast.parse(text).body if isinstance(n,ast.FunctionDef) and n.name=='audit_checkpoint');node.decorator_list=[];scope={'Path':Path,'subprocess':subprocess,'time':time,'volume':LocalVolume()}
 exec(compile(ast.Module(body=[node],type_ignores=[]),'audited_cpu_export_without_old_retention','exec'),scope)
 os.chdir(ROOT/cfg['runtime_overlay'])
 result=scope['audit_checkpoint'](cfg,step)
 counters=result['optimizer_rank0_update_counters'][str(step)];assert counters['minimum']==counters['maximum']==step*8
 import torch
 saved=torch.load(RUN/f'global_step_{step}'/'data.pt',map_location='cpu',weights_only=False);cursor=saved['_snapshot']['_main_snapshot']['_sampler_iter_state']['samples_yielded'];assert cursor==step*32
 assert all(x['scheduler']['last_epoch']==step for x in result['extra_states'])
 write_json(RUN/f'continuation_update_semantics_{step}.json',{'optimizer_updates':step*8,'scheduler_epoch':step,'sampler_cursor':cursor,'passed':True})
 event('export_verified',step=step)
def shards(out):
 m=read_json(out/'manifest.json');reqs=read_jsonl(out/'generation_requests.jsonl')
 if not m['test']:return [out]
 sampleids=[s['sample_id'] for s in read_json(m['samples_file'])];groups=[[] for _ in range(8)]
 for i in range(0,len(sampleids),16):groups[(i//16)%8].extend(sampleids[i:i+16])
 paths=[]
 for i,ids in enumerate(groups):
  d=out/f'shard_{i}';d.mkdir(exist_ok=True);selected=[q for q in reqs if q['sample_id'] in set(ids)];child={**m,'sample_count':len(ids),'request_count':len(selected),'requests_sha256':digest(selected),'api_cap_usd':170/8};write_json(d/'manifest.json',child);(d/'generation_requests.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in selected));paths.append(d)
 return paths
def validate(out):
 m=read_json(out/'manifest.json');reqs={q['cache_key']:q for q in read_jsonl(out/'generation_requests.jsonl')};rows=read_jsonl(out/'generations.jsonl');assert len(rows)==len(reqs)==m['request_count'] and len({z['cache_key'] for z in rows})==len(rows)
 import hashlib
 for z in rows:
  assert all(z.get(k)==v for k,v in reqs[z['cache_key']].items())
  if z['status']=='generated':assert hashlib.sha256(z['raw_generation'].encode()).hexdigest()==z['generation_sha256']
 return rows
def infer(out):
 guard();m=read_json(out/'manifest.json');remote='/runs/'+cfg['run_id']+'/evaluations/'+out.relative_to(RUN/'evaluations').as_posix()
 if (out/'generation_result.json').exists():validate(out);return
 key='generation-'+m['target']+'-'+out.name
 if (out/'modal_call.json').exists():
  call=modal.FunctionCall.from_id(read_json(out/'modal_call.json')['call_id']);result=call.get(timeout=min(7800,max(1,deadline-time.time()-120)))
  for name in ['generations.jsonl','generation_result.json','no_repeat_runtime.jsonl','gpu_samples.csv']:(out/name).write_bytes(b''.join(volume.read_file(remote+'/'+name)))
  validate(out);assert result['records']==m['request_count'];return
 budget.reserve_cost(key,7,'A1001-withCPU-RAM-timeout-upper')
 with volume.batch_upload(force=True) as batch:batch.put_file(out/'manifest.json',remote+'/manifest.json');batch.put_file(out/'generation_requests.jsonl',remote+'/generation_requests.jsonl')
 call=generate_existing.spawn('/workspace/humanlm-cache'+remote+'/manifest.json');write_json(out/'modal_call.json',{'call_id':call.object_id,'reserved_usd':7});event('modal_generation_spawned',target=m['target'],shard=out.name,call_id=call.object_id)
 try:result=call.get(timeout=min(7800,max(1,deadline-time.time()-120)))
 except BaseException:call.cancel(terminate_containers=True);raise
 for name in ['generations.jsonl','generation_result.json','no_repeat_runtime.jsonl','gpu_samples.csv']:(out/name).write_bytes(b''.join(volume.read_file(remote+'/'+name)))
 validate(out);assert result['records']==m['request_count'];event('generation_verified',target=m['target'],shard=out.name,records=result['records'])
def score(out,workers=32):
 guard()
 if (out/'score_complete.json').exists():return summarize(out/'manifest.json')
 with (out/'score.log').open('a') as log:
  code=subprocess.run([sys.executable,'evaluation/continuation_eval.py','--score-manifest',str(out/'manifest.json'),'--workers',str(workers)],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT).returncode
 if code:raise RuntimeError('Scorer failed; raw generations and paid caches preserved: '+str(out))
 return read_json(out/'summary.json')

def transfer_model(step):
 receipt=RUN/f'modal_export_transfer_{step}.json';folder=RUN/f'export_step_{step}';proof=read_json(RUN/f'export_verification_step_{step}.json')
 with (RUN/f'export_transfer_{step}.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  if receipt.exists():assert read_json(receipt)['verification_sha256']==digest(proof);return
  guard();remote='/runs/'+cfg['run_id']
  with volume.batch_upload(force=True) as batch:batch.put_directory(folder,remote+'/'+folder.name);batch.put_file(RUN/f'export_verification_step_{step}.json',remote+f'/export_verification_step_{step}.json')
  write_json(receipt,{'step':step,'verification_sha256':digest(proof),'upload_complete':True});event('model_transferred',step=step)
def remove_old_inference_weights(step):
 if step>=cfg['schedule_horizon_steps']:return
 folder=(RUN/f'export_step_{step}').resolve();assert folder.parent==RUN.resolve() and folder.name==f'export_step_{step}' and RUN.name=='opinion-stretch-550-runpod-20261129'
 if folder.exists():shutil.rmtree(folder)
 pin=(RUN/'.eval-staging'/str(step)).resolve();assert pin.parent== (RUN/'.eval-staging').resolve()
 if pin.exists():shutil.rmtree(pin)
 remote='/runs/'+cfg['run_id']+f'/export_step_{step}';assert remote.startswith('/runs/opinion-stretch-550-runpod-20261129/export_step_')
 try:volume.remove_file(remote,recursive=True)
 except (FileNotFoundError,modal.exception.NotFoundError):pass
 event('temporary_inference_weights_removed',step=step,scientific_outputs_preserved=True)
def run_bundle(out):
 m=read_json(out/'manifest.json');transfer_model(m['step']);paths=shards(out)
 def work(d):infer(d);return score(d,8 if m['test'] else 32)
 if m['test']:
  with ThreadPoolExecutor(max_workers=8) as pool:results=list(pool.map(work,paths))
  for name in ['generations.jsonl','scores.jsonl','missing.jsonl']:
   combined=[]
   for d in paths:combined.extend(read_jsonl(d/name))
   (out/name).write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in combined))
  validate(out);result=summarize(out/'manifest.json');write_json(out/'score_complete.json',{'processed':3364*8,'shards':8,'missing':sum(x['metrics']['response_alignment']['missing'] for x in results)})
 else:result=work(out);remove_old_inference_weights(m['step'])
 event('evaluation_complete',target=m['target'],step=m['step']);return result
def model_export_ready(step):
 checkpoint=RUN/f'global_step_{step}';return checkpoint.exists() and (RUN/'latest_checkpointed_iteration.txt').exists() and int((RUN/'latest_checkpointed_iteration.txt').read_text())>=step
def save_state(futures):
 metrics=read_jsonl(RUN/'train_metrics.jsonl');last=metrics[-1] if metrics else {};gpu=subprocess.check_output(['nvidia-smi','--query-gpu=index,utilization.gpu,utilization.memory,memory.used','--format=csv,noheader,nounits'],text=True)
 statuses={name:('done' if fut.done() and not fut.exception() else 'error' if fut.done() else 'running') for name,fut in futures.items()};state={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'last_training_step':last.get('step',last.get('global_step',276)),'last_metric':last,'gpu_csv':gpu,'evaluations':statuses,'total_upper_usd':costs(cfg),'phase_upper_usd':costs(cfg)-clock['prior_total_upper_usd'],'phase_cap_usd':650,'cumulative_cap_usd':1250,'target':550};write_json(BASE/'live_status.json',state)
 return state
def main():
 wb=None
 try:
  import wandb
  wb=wandb.init(entity=cfg['wandb']['entity'],project=cfg['wandb']['project'],id=cfg['run_id']+'-evaluations',resume='allow',name='Opinion550 validation and test',group=cfg['run_id'],job_type='evaluation',dir=str(BASE));wb.define_metric('checkpoint_step');wb.define_metric('validation/*',step_metric='checkpoint_step');wb.define_metric('test/*',step_metric='checkpoint_step');write_json(BASE/'wandb_evaluation.json',{'url':wb.url})
 except Exception as exc:event('wandb_fallback',error_type=type(exc).__name__)
 futures={};logged=set();exported=set();errors=set()
 try:
  with modal.enable_output(),app.run(),ThreadPoolExecutor(max_workers=2) as pool:
   while True:
    for step in cfg['validation_evaluation_steps']:
     target='validation_'+str(step)
     if target not in futures and model_export_ready(step):
      guard();export(step);out=prepare(cfg,step);exported.add(step);futures[target]=pool.submit(run_bundle,out);event('evaluation_submitted',target=target)
    if 550 in exported and 'test_550' not in futures:
     out=prepare(cfg,550,test=True);futures['test_550']=pool.submit(run_bundle,out);event('final_test_submitted',step=550)
    for name,fut in futures.items():
     if not fut.done() or name in logged or name in errors:continue
     if fut.exception():errors.add(name);(RUN/'STOP_AFTER_STEP').touch();event('evaluation_error',target=name,error=str(fut.exception())[:500]);continue
     result=fut.result();logged.add(name)
     if wb:
      prefix='test' if name.startswith('test_') else 'validation';wb.log({'checkpoint_step':result['step'],**{prefix+'/'+k:v['mean'] for k,v in result['metrics'].items() if v['mean'] is not None},**{'coverage/'+prefix+'/'+k:v['count'] for k,v in result['metrics'].items()}})
    state=save_state(futures)
    text='<!-- CONTINUATION550_LIVE_START -->\n# Active276 to550 continuation\n\nUpdated UTC: '+state['utc']+'\nTarget550; current step '+str(state['last_training_step'])+'. Parent276 artifacts retained. SixModal fixed500 RQ1 panels at300:50:550; terminal550full3364RQ1test.\nEstimated cumulativeUS$'+format(state['total_upper_usd'],'.2f')+' /1250; phaseUS$'+format(state['phase_upper_usd'],'.2f')+' /650;10h stage window.\nEvaluation jobs: '+json.dumps(state['evaluations'])+'\nScientific outputs remain Pod-only. Local code mirror: /home/ruich/workspace/repos/cs329h-code.\n<!-- CONTINUATION550_LIVE_END -->\n'
    import re
    status=ROOT/'STATUS.md';old=status.read_text();a='<!-- CONTINUATION550_LIVE_START -->';b='<!-- CONTINUATION550_LIVE_END -->';updated=re.sub(re.escape(a)+r'.*?'+re.escape(b),lambda _:text,old,flags=re.S) if a in old else text+'\n'+old;tmp=status.with_name('.STATUS550.tmp');tmp.write_text(updated);os.replace(tmp,status)
    if wb:wb.log({'health/latest_training_step':state['last_training_step'],'health/evaluation_jobs_completed':len(logged),'cost/cumulative_upper_usd':state['total_upper_usd']})
    if errors:event('paused_for_evaluation_error',targets=sorted(errors));break
    if len(logged)==7:event('all_evaluation_jobs_complete');break
    if time.time()>deadline-120 or state['total_upper_usd']>=1245 or state['phase_upper_usd']>=645:(RUN/'STOP_AFTER_STEP').touch();event('stage_guard_stop');break
    if (RUN/'training_exit.json').exists() and (RUN/'trainer_pid.json').exists():
     exit_state=read_json(RUN/'training_exit.json');pid=read_json(RUN/'trainer_pid.json')['pid'];stat=Path(f'/proc/{pid}/stat')
     alive=stat.exists() and stat.read_text().split()[2]!='Z'
     if not alive and exit_state.get('returncode')!=0:event('training_error',returncode=exit_state.get('returncode'));break
     if not alive and exit_state.get('returncode')==0 and int(exit_state.get('latest_checkpoint') or 0)<550:event('training_stopped_before_target');break
    time.sleep(30)
 finally:
  if wb:wb.finish()
if __name__=='__main__':
 lock=(BASE/'watcher.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 assert read_json(BASE/'modal_cpu_probe.json')['passed']
 try:main()
 except BaseException:
  (RUN/'STOP_AFTER_STEP').touch();event('controller_error',error=traceback.format_exc()[-2500:]);raise
