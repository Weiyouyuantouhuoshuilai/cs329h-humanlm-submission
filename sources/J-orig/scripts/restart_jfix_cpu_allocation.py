import os,sys,time,json,subprocess,psutil
from pathlib import Path
R=Path('/workspace/cs329h-research-jcn-20261203');ctl=Path('/workspace/jcn-control');sys.path[:0]=[str(R/'src'),str(R/'runtime'),str(R/'runtime/recipe'),str(R/'evaluation')]
from humanlm_project.credentials import load_project_env
load_project_env(R);os.environ.update(HUMANLM_COMPUTE_BACKEND='runpod',PYTHONPATH=':'.join(sys.path[:4]),PATH=str(Path(sys.executable).parent)+':'+os.environ['PATH'])
from humanlm_project.io import read_json,write_json
old=read_json(ctl/'processes.json')['J-fix'];r=Path('/workspace/humanlm-cache/research/runs')/old['run_id'];assert not (r/'train_metrics.jsonl').exists() and not (r/'judge_attempts.jsonl').exists()
parent=psutil.Process(old['pid']);children=parent.children(recursive=True)
for p in reversed(children):
 try:p.terminate()
 except psutil.NoSuchProcess:pass
try:parent.terminate()
except psutil.NoSuchProcess:pass
_,alive=psutil.wait_procs(children+[parent],timeout=8)
for p in alive:
 try:p.kill()
 except psutil.NoSuchProcess:pass
c=read_json(ctl/'J-fix.json');c['run_id']+='-r1';b=read_json(ctl/'J-fix.bindings.json');b['ray_cpus']=16
write_json(ctl/'J-fix.json',c);write_json(ctl/'J-fix.bindings.json',b)
from humanlm_project.research_runtime import compile_launch
spec=compile_launch(c,b);auth=read_json(ctl/'stage.json')
for kind in ['preflight','train','export']:auth['actions'][kind+'/'+c['run_id']]=spec['authorization_identity']
auth['training_stop_ceiling_by_run'][c['run_id']]=276;auth['export_steps_by_run'][c['run_id']]=[25,75,125,175,225,276];write_json(ctl/'stage.json',auth)
from humanlm_project.research_preflight import preflight
out=Path('/workspace/humanlm-cache/research/runs')/c['run_id'];out.mkdir(exist_ok=False)
preflight(c,b,auth,model_receipt=read_json('/workspace/humanlm-cache/models/Qwen3-8B.export_receipt.json'),identity_manifest='/workspace/research-recovered/data/identity/manifest.json',training_manifest='/workspace/humanlm-cache/research/data/jfix-20261203/manifest.json',judge_probe_receipt=None,output=out/'preflight.json',checks_during_training=True)
job={'project_root':str(R),'config_file':str(ctl/'J-fix.json'),'bindings_file':str(ctl/'J-fix.bindings.json'),'asset_receipt':str(out/'preflight.json')};write_json(ctl/'train-jfix.json',job)
f=(ctl/'jfix-r1-launcher.log').open('a');p=subprocess.Popen([sys.executable,'-m','humanlm_project.research_jobs','train','--job',str(ctl/'train-jfix.json'),'--execute','--authorization',str(ctl/'stage.json')],cwd=R,env=os.environ,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
write_json(ctl/'processes.json',{'J-fix':{'pid':p.pid,'run_id':c['run_id'],'submitted_unix':time.time(),'ray_cpus':16},'project':str(R),'discarded_untrained_run':old})
print('JFIX_REAL_TRAINER_RELAUNCHED',p.pid,'CPU16',flush=True)