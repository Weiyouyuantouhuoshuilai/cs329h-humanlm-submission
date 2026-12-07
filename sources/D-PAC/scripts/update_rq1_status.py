"""Update the existing STATUS.md from durable progress; no model/API calls."""
import datetime,os,re,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from humanlm_project.io import read_json
out=ROOT/'artifacts/rq1-direct-v1';paper=ROOT/'artifacts/runpod-bootstrap/evaluations/paper_test';path=ROOT/'STATUS.md';start='<!-- RQ1_LIVE_START -->';end='<!-- RQ1_LIVE_END -->'
while True:
 progress=read_json(out/'progress_latest.json');monitor=read_json(out/'monitor_latest.json');gen=sum(w['records'] for w in monitor['targets']);done=(out/'scoring/complete.json').exists();paper_done=(paper/'summary.anthropic.json').exists()
 lines=[start,'# Current execution status','',f"Updated UTC: {datetime.datetime.now(datetime.timezone.utc).isoformat()}",'','- Training: full276 complete,6h23m08s wall; verified final checkpoint on Pod.',f'- RQ1 direct-state generation: {gen}/24000; fixed500x6 per Base and7checkpoints.',f"- RQ1 scoring: {progress['scores_accepted']} accepted; {progress['technical_or_exhausted_missing']} missing; "+('finished.' if done else 'running.'),'- Paper3364 generation: complete; scoring '+('finished.' if paper_done else f"running, {progress['paper_score_records']}/6728 records."),f"- Estimated cumulative upper cost: US${monitor['estimated_total_upper_usd']:.2f}; approved total550, RQ1 API150; original24h limit.",'- All scientific data/results remain Pod-only; code synced to /home/ruich/workspace/repos/cs329h-code.','- Live W&B and CLI: docs/RQ1_QUICKSTART.md; future750 continuation not started.',end,'']
 block='\n'.join(lines);old=path.read_text();text=re.sub(re.escape(start)+r'.*?'+re.escape(end),lambda _:block,old,flags=re.S) if start in old else block+'\n'+old
 temporary=path.with_name('.STATUS.rq1.tmp');temporary.write_text(text);os.replace(temporary,path)
 if done and paper_done:break
 time.sleep(60)
