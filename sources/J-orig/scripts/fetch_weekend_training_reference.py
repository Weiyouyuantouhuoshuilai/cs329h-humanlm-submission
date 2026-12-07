"""Read-only historical training reference; no policy/Judge calls."""
import sys,json,hashlib
from pathlib import Path
from jcn_common import setup,DATA
setup()
import wandb
out=DATA/'historical-reference';out.mkdir(parents=True,exist_ok=True)
config=Path('/workspace/research-recovered/reference_original/configs/runpod/opinion_joint.json');c=json.loads(config.read_text());p=config.parents[2]/c['evaluation_protocol'];proto=json.loads(p.read_text());(out/'original_evaluation_protocol.json').write_text(json.dumps(proto,indent=2));print('HISTORICAL_EVALUATION_PROTOCOL',json.dumps(proto)[:2500])
try:
 r=wandb.Api(timeout=15).run('r92chen-tredence/cs329h-humanlm/'+c['run_id']);keys=['_step','actor/pg_loss','actor/kl_loss','actor/grad_norm','response_length/mean','timing_s/step'];rows=list(r.scan_history(keys=keys,page_size=500))
 (out/'training_history.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in rows));receipt={'source':'W&B readonly','run_id':c['run_id'],'rows':len(rows),'state':r.state,'keys':keys,'judge_protocol_different':True,'no_new_model_calls':True};(out/'training_reference_receipt.json').write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt))
except Exception as e:print('HISTORICAL_HISTORY_UNAVAILABLE',type(e).__name__,str(e)[:200])
source=Path('/workspace/research-recovered/reference_original/analysis/output/runpod/generation_health_trajectory.json');(out/source.name).write_bytes(source.read_bytes());print('HISTORICAL_GENERATION_HEALTH_ARCHIVE_PRESERVED')