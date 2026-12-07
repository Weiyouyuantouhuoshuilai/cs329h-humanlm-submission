"""Run existing C/N workflow in the free four-GPU slot; no P0 dependencies."""
import os,sys,time,json,subprocess,shutil
from pathlib import Path
os.environ['HUMANLM_RESEARCH_PROJECT']='/workspace/cs329h-research-cn-20261203'
R=Path(os.environ['HUMANLM_RESEARCH_PROJECT']);J=Path('/workspace/cs329h-research-jcn-20261203');CTL=Path('/workspace/jcn-control')
if not R.exists():
 R.mkdir()
 for name in ['src','evaluation','configs','research','infra','scripts']:shutil.copytree(J/name,R/name,ignore=shutil.ignore_patterns('__pycache__'))
 for name in ['runtime','external','.env']:(R/name).symlink_to(J/name,target_is_directory=name!='.env')
 shutil.copy2(CTL/'cn-research-with-extension.py',R/'src/humanlm_project/research.py')
from jcn_common import setup,update_auth,eval_auth,DATA
setup()
from humanlm_project.io import read_json,write_json,digest
from humanlm_project.research_workflow import compile_workflow,write_bundle,status,materialize,run_node,validate_graph
from humanlm_project.research_runtime import compile_launch

def child(bundle,node,authfile):
 from humanlm_project.research_jobs import dispatch
 from jcn_common import score
 plan=read_json(Path(bundle)/'workflow.json');a=read_json(authfile) if authfile else None
 def execute(command,job,auth):
  if command=='collect' and (Path(job['directory'])/'local_cache_receipt.json').exists():
   import hashlib
   d=Path(job['directory']);receipt=read_json(d/'local_cache_receipt.json')
   assert receipt['manifest_sha256']==digest(read_json(d/'manifest.json'))
   assert receipt['generations_sha256']==hashlib.sha256((d/'generations.jsonl').read_bytes()).hexdigest()
   return receipt
  if command=='score':return score(job['directory'])
  return dispatch(command,job,auth)
 print(json.dumps(run_node(plan,Path(bundle),node,a,executor=execute)),flush=True)

if len(sys.argv)>1 and sys.argv[1]=='child':child(sys.argv[2],sys.argv[3],sys.argv[4]);raise SystemExit(0)
while not Path('/workspace/humanlm-cache/models/humanlm-opinion-175.export_receipt.json').exists():time.sleep(10)
a=read_json(CTL/'stage.json');assets=read_json(R/'research/workflows/assets.example.json');assets.update(project_root=str(R),runtime_root=str(R/'runtime'),recipe=str(R/'external/humanlm/humanlm'),storage_root='/workspace/humanlm-cache/research',workflow_root=str(DATA/'workflow-r2'),train_samples='/workspace/humanlm-cache/research/raw-train/samples.json',train_source_manifest='/workspace/humanlm-cache/research/raw-train/source_manifest.json',validation_samples=str(DATA/'inputs/validation500/samples.json'),validation_source_manifest=str(DATA/'inputs/validation500/source_manifest.json'),deadline_unix=a['deadline_unix'])
assets['completed_AB']={x:str(DATA/'B500-statev1'/x) for x in ['A','B']}
assets['reuse']['H_validation']['public_h_reuse']={'source_directory':str(DATA/'rq1-public-qh-20261130/v500/H'),'calibration_directory':None}
spec=read_json(R/'research/workflows/abcn-d.json');spec.update(workflow_id='rq2-jcn-20261203',training_pool_rows=4096,judges_sha256=digest(read_json(R/'configs/training_judges.json')),judge_protocol=read_json(R/'configs/training_judges.json')['protocol_id'])
profile=read_json(R/'research/workflows/resources-sequential.example.json');slot=profile['slots']['primary'];slot.update(gpu_ids=[4,5,6,7],ray_cpus=16);slot['ray_ports']={'head':17379,'node_manager':17401,'object_manager':17402,'dashboard':17403,'metrics':17404,'worker_min':17500,'worker_max':17699}
plan=compile_workflow(spec,assets,profile,read_json(R/'configs/training_judges.json'))
remove={'judges'}|{f'{x}-train-{n}' for x in ['c','n'] for n in [2,3,5]}|{f'{x}-export-2' for x in ['c','n']}
plan['nodes']=[n for n in plan['nodes'] if n['id'] not in remove]
for n in plan['nodes']:
 n['depends_on']=[x for x in n['depends_on'] if x not in remove]
 label=n['id'];job=n['job']
 if label in ['c-freeze','n-freeze']:
  job['config']['science']['horizon']=100;job['checkpoints']=[2,3,5,25,50,100];job['bindings'].update(checkpoint_frequency=25,checkpoint_keep=1)
 if label in ['c-preflight','n-preflight']:
  job['config_file']['$ref']=job['config_file']['$ref'].rsplit('/',1)[0]+'/25';job['checks_during_training']=True;job['judge_probe_receipt']=None
 if label in ['c-train-25','n-train-25']:
  job.pop('resume',None);job.pop('resume_receipt',None);n['depends_on']=[label[0]+'-preflight',label[0]+'-freeze']
 if label in ['C25-prepare','N25-prepare']:job['panel_size']=500
validate_graph(plan);bundle=Path(assets['workflow_root'])
if (bundle/'workflow.json').exists():plan=read_json(bundle/'workflow.json')
else:write_bundle(plan,bundle)
write_json(CTL/'CN-plan-summary.json',{'formal_horizon':100,'initial_execution_target':50,'extension_requires_observed_benefit':True,'pool_rows':4096,'GPU':[4,5,6,7],'CPU':16,'validation_panel':500,'workflow':str(bundle),'conditions':['C','N'],'no_length_penalty':True})
children={};failed={};statefile=CTL/'CN-state.json'
import psutil
class ExistingChild:
 def __init__(self,p):self.pid=p.pid;self.returncode=None
 def poll(self):
  if psutil.pid_exists(self.pid):return None
  self.returncode=0;return 0
for pp in psutil.process_iter(['pid','cmdline']):
 args=pp.info['cmdline'] or []
 if pp.pid!=os.getpid() and 'child' in args and '/workspace/jcn-control/run-cn-workflow.py' in args:
  idx=args.index('child')
  if len(args)>idx+2 and args[idx+1]==str(bundle):children[args[idx+2]]=ExistingChild(pp)
while time.time()<a['deadline_unix']:
 for name,p in list(children.items()):
  if p.poll() is None:continue
  if p.returncode:failed[name]={'exit_code':p.returncode,'log':str(CTL/(name+'.log'))}
  del children[name]
 st=status(plan,bundle);write_json(statefile,{**st,'active':{k:v.pid for k,v in children.items()},'failed':failed,'unix_time':time.time()})
 if failed:print('CN_NODE_FAILURE',json.dumps(failed),flush=True);break
 if len(st.get('complete',[]))==len(plan['nodes']):print('CN50_WORKFLOW_COMPLETE',flush=True);break
 busy=set(g for name in children for node in plan['nodes'] if node['id']==name for g in node['gpu_ids'])
 ready=sorted(st['ready'],key=lambda name:(name.startswith('n-'),name))
 for name in ready:
  if name in children or len(children)>=5:continue
  node=next(n for n in plan['nodes'] if n['id']==name)
  if set(node['gpu_ids'])&busy:continue
  if name.startswith('n-') and node['gpu_ids'] and 'c-train-50' not in st.get('complete',[]):continue
  job=materialize(plan,bundle,node);auth=read_json(CTL/'stage.json')
  if node['command'] in ['preflight','train','export']:
   c=read_json(job['config_file']);b=read_json(job['bindings_file']);launch=compile_launch(c,b)
   def change(z):
    for k in ['preflight','train','export']:z['actions'][k+'/'+c['run_id']]=launch['authorization_identity']
    z['training_stop_ceiling_by_run'][c['run_id']]=100;z['export_steps_by_run'][c['run_id']]=[25,50,100]
   auth=update_auth(change)
  elif node['command'] in ['submit','collect','score']:auth=eval_auth(job['directory'])
  if not node['paid']:
   try:print('CN_NODE',name,json.dumps(run_node(plan,bundle,name,auth if node['command'] in ['prepare-eval','prepare-eval-eligibility'] else None)),flush=True)
   except Exception as e:failed[name]={'error':str(e)[:600]};write_json(statefile,{**st,'failed':failed});raise
   continue
  af=CTL/(name+'-auth.json');write_json(af,auth);log=(CTL/(name+'.log')).open('a')
  p=subprocess.Popen([sys.executable,__file__,'child',str(bundle),name,str(af)],cwd=R,env=os.environ,stdout=log,stderr=subprocess.STDOUT,start_new_session=True);children[name]=p;busy.update(node['gpu_ids']);print('CN_NODE_STARTED',name,p.pid,flush=True)
 time.sleep(10)