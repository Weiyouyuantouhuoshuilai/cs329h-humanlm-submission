from pathlib import Path
import json,time,re,subprocess
ctl=Path('/workspace/jcn-control');p=ctl/'processes.json';state=json.loads(p.read_text());out={'unix_time':time.time(),'runs':{}}
for label,item in state.items():
 if not isinstance(item,dict) or 'run_id' not in item:continue
 r=Path('/workspace/humanlm-cache/research/runs')/item['run_id'];rows=[]
 f=r/'train_metrics.jsonl'
 if f.exists():rows=[json.loads(l) for l in f.read_text().splitlines() if l.strip()]
 rec={'run_id':item['run_id'],'pid':item['pid'],'completed_step':rows[-1]['global_step'] if rows else 0}
 if rows:
  m=rows[-1]['metrics'];rec['metrics']={k:v for k,v in m.items() if k in ['actor/pg_loss','actor/kl_loss','actor/grad_norm','timing_s/step','timing_s/gen','response_length/mean']};rec['recent_step_seconds']=[x['metrics'].get('timing_s/step') for x in rows[-5:]]
 f=r/'console.log'
 if f.exists():
  ll=f.read_text(errors='replace').splitlines();rec['last_events']=[re.sub(r'\x1b\[[0-9;]*m','',l)[:450] for l in ll[-40:] if len(l)<1000 and not any(t in l for t in ['raw_generation','all_valid_rate'])][-8:]
 rec['wandb_session_directories']=len(list((r/'wandb').glob('run-*')))
 rec['judge_successes']=sum(1 for _ in (r/'judge_metrics.jsonl').open()) if (r/'judge_metrics.jsonl').exists() else 0
 out['runs'][label]=rec
out['gpu']=subprocess.check_output(['nvidia-smi','--query-gpu=index,utilization.gpu,memory.used','--format=csv,noheader'],text=True)
out['assets_tail']='\n'.join((ctl/'prepare-assets-resume.log').read_text(errors='replace').splitlines()[-3:])[-800:]
(ctl/'status.json').write_text(json.dumps(out,indent=2));print(json.dumps(out))