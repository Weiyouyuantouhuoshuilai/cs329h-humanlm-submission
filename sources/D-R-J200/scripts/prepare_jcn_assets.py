import sys,os,json,time,shutil,hashlib,subprocess
from pathlib import Path
R=Path('/workspace/cs329h-research-jcn-20261203');sys.path.insert(0,str(R/'src'))
from humanlm_project.credentials import load_project_env
load_project_env(R);os.environ['HUMANLM_COMPUTE_BACKEND']='runpod'
from humanlm_project.io import read_json,write_json,digest
from humanlm_project.research import H
ctl=Path('/workspace/jcn-control');auth=read_json(ctl/'stage.json');auth['actions']['model/'+H['repository']]=digest(H);write_json(ctl/'stage.json',auth)
# Retain both completed P0 step60 checkpoints and all logs; remove only obsolete P0 debug/intermediate checkpoints.
runs=Path('/workspace/humanlm-cache/research/runs');finals=[runs/f'research-p0-com-{a}60-cerebras-json-v2/global_step_60' for a in ['native','penalty']]
for p in finals:
 receipt=read_json(p.parent/'latest_recovery_receipt.json');assert receipt['step']==60
 assert (p/'data.pt').is_file() and all((p/'actor'/f'model_world_size_4_rank_{k}.pt').is_file() for k in range(4))
removed=[]
for r in list(runs.iterdir()):
 inv=r/'active_invocation.json'
 if not inv.is_file():continue
 try:condition=read_json(inv)['config']['condition']
 except (KeyError,ValueError):continue
 if condition not in ['Com-native','Com-penalty']:continue
 for p in r.glob('global_step_*'):
  if not p.is_dir() or p.is_symlink():continue
  try:step=int(p.name.split('_')[-1])
  except ValueError:continue
  if step>=60:continue
  resolved=p.resolve()
  if not resolved.is_relative_to(runs.resolve()) or resolved.parent!=r.resolve():raise ValueError('Unsafe checkpoint retention path')
  total=sum(x.stat().st_size for x in p.rglob('*') if x.is_file());shutil.rmtree(p);removed.append({'path':str(p),'apparent_bytes':total})
write_json(ctl/'p0-intermediate-retention.json',{'kept':[str(p) for p in finals],'removed':removed,'all_raw_logs_and_analysis_retained':True,'free_gib_after':shutil.disk_usage('/workspace').free/2**30})
print('KEPT_P0_FINAL60_BOTH; PRUNED_INTERMEDIATES',len(removed),'FREE_GIB',shutil.disk_usage('/workspace').free/2**30,flush=True)
# Restore only reusable small endpoint assets directly Modal -> Pod.
import modal
vol=modal.Volume.from_name('cs329h-humanlm-training',create_if_missing=False,version=2)
root=Path('/workspace/humanlm-cache/research/jcn-20261203');names=['manifest.json','generation_requests.jsonl','generations.jsonl','scores.jsonl','samples.json','summary.json','no_repeat_runtime.jsonl']
for remote,local in [('/research/B500-statev1/A',root/'B500-statev1/A'),('/research/B500-statev1/B',root/'B500-statev1/B'),('/research/rq1-public-qh-20261130/v500/H',root/'rq1-public-qh-20261130/v500/H'),('/research/open-judge-thinking-20261201/gptoss120_medium',root/'open-judge-thinking-20261201/gptoss120_medium')]:
 local.mkdir(parents=True,exist_ok=True)
 for name in names:
  try:
   with (local/name).open('wb') as f:
    for chunk in vol.read_file(remote+'/'+name):f.write(chunk)
  except (FileNotFoundError,modal.exception.NotFoundError):(local/name).unlink(missing_ok=True)
 print('RESTORED_ENDPOINT_FILES',remote,[p.name for p in local.iterdir()],flush=True)
a=root/'B500-statev1/A/samples.json';ss=read_json(a);assert len(ss)==500
p=root/'inputs/validation500';write_json(p/'samples.json',ss);write_json(p/'source_manifest.json',{'source':'existing_A_B_fixed_validation500','samples_sha256':digest(ss),'rows':500,'test_accessed':False})
print('VALIDATION500_RESTORED',len(ss),flush=True)
from humanlm_project.research_assets import prepare_model
model=Path('/workspace/humanlm-cache/models/humanlm-opinion-175')
if not (model.parent/(model.name+'.export_receipt.json')).exists():prepare_model(R,H,model,auth)
print('OFFICIAL_H175_READY',flush=True)