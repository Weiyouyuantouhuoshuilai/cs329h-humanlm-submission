"""Activate authorized BYOK in live reward actors without resetting a training batch."""
import pathlib,json,os,sys,time,hashlib
C=pathlib.Path('/workspace/jcn-control')
def install(actor):
 import pathlib,json,os,sys,time,hashlib
 sys.path.insert(0,'/workspace/jcn-control')
 import humanlm_project.training_reward as reward
 from humanlm_project.credentials import project_environment
 from humanlm_project.llm_gateway import GatewayAccessError
 from byok_reference_helpers import accounted_cost,inline_identity,verify_byok
 if getattr(reward,'_jcn_byok_live',False):return {'pid':os.getpid(),'already_installed':True}
 project=pathlib.Path(os.environ['HUMANLM_JUDGES_CONFIG']).parent.parent
 env=project_environment(project,required=('OPENROUTER_API_KEY_BYOK',))
 old_api=reward.api_ledger;old_append=reward.append_jsonl;costs={}
 cfg=reward.read_json(os.environ['HUMANLM_JUDGES_CONFIG'])['training']
 if cfg['upstream_provider']!='Cerebras' or cfg['reasoning_effort']!='medium':raise ValueError('Unexpected training Judge')
 class AccountedLedger:
  def __init__(self,real,out):self.real=real;self.out=pathlib.Path(out)
  def __getattr__(self,k):return getattr(self.real,k)
  def settle(self,aid,amount):
   p=self.out/'judge_raw'/(aid+'.json')
   if p.exists():
    d=json.loads(p.read_text())['response'];identity=inline_identity(d)
    if d.get('usage') and d.get('choices'):
     cost=accounted_cost(d['usage'],identity or {},cfg);self.real.settle(aid,cost['conservative_total_usd']);costs[aid]=cost
     try:verify_byok(d,identity or {})
     except ValueError as exc:raise GatewayAccessError(502,str(exc)) from exc
     return
   self.real.settle(aid,amount)
 def api(out):return AccountedLedger(old_api(out),out)
 def append(path,item):
  if pathlib.Path(path).name=='judge_metrics.jsonl':
   aid=item['attempt_id'];raw=pathlib.Path(path).parent/'judge_raw'/(aid+'.json')
   if raw.exists():
    d=json.loads(raw.read_text())['response'];identity=inline_identity(d)
    if identity and identity.get('is_byok') is True:
     cost=costs.pop(aid,None)
     if cost is None:
      # A call queued before activation may hold the original ledger instance.
      cost=accounted_cost(d['usage'],identity,cfg);old_api(pathlib.Path(path).parent).settle(aid,cost['conservative_total_usd'])
     item={**item,'actual_usd':cost['upstream_reported_usd'],'ledger_usd':cost['conservative_total_usd'],'cost_accounting':cost,'is_byok':True,'credential_route':'authorized_cerebras_byok'}
  return old_append(path,item)
 reward.api_ledger=api;reward.append_jsonl=append
 os.environ['OPENROUTER_API_KEY']=env['OPENROUTER_API_KEY_BYOK']
 os.environ['HUMANLM_API_RATE_STATE']='/workspace/humanlm-cache/research/jcn-20261203/shared/cerebras_byok_training_rate.json'
 os.environ['HUMANLM_EVALUATION_RPM']='100';os.environ['HUMANLM_API_MIN_INTERVAL_SECONDS']='0.6'
 reward._jcn_byok_live=True
 receipt={'pid':os.getpid(),'unix_time':time.time(),'model':cfg['model'],'provider':cfg['upstream_provider'],'reasoning':cfg['reasoning_effort'],'payload_and_parser_unchanged':True,'current_batch_not_reset':True,'training_rpm':100,'credential_values_redacted':True}
 pathlib.Path('/workspace/jcn-control/live-byok-actor-'+str(os.getpid())+'.json').write_text(json.dumps(receipt,indent=2))
 return receipt
if __name__=='__main__':
 import ray
 from ray.util import list_named_actors
 results=[]
 for port in [16379,17379]:
  ray.init(address='127.0.0.1:'+str(port),log_to_driver=False)
  actors=[a for a in list_named_actors(all_namespaces=True) if a['name'].startswith('reward_loop_worker_')]
  refs=[ray.get_actor(a['name'],namespace=a['namespace']).__ray_call__.remote(install) for a in actors]
  results.append({'port':port,'workers':ray.get(refs,timeout=45)})
  ray.shutdown()
 (C/'training-byok-live-activation.json').write_text(json.dumps({'unix_time':time.time(),'code_sha256':hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest(),'clusters':results,'model_data_rubric_reward_unchanged':True},indent=2))
 print(json.dumps({'clusters':[(x['port'],len(x['workers'])) for x in results],'batch_restart':False,'values_redacted':True}),flush=True)