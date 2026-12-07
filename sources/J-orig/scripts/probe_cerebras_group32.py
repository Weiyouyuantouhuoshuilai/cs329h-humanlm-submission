"""One bounded replay of existing four-candidate prompts on Cerebras via OpenRouter.
Run on Pod only. Stores raw requests/responses on Pod; prints aggregate progress.
"""
import concurrent.futures as cf,hashlib,json,math,os,re,time,uuid,statistics
from pathlib import Path
import requests
from humanlm_project.credentials import project_environment
from humanlm_project.budget import Ledger
from humanlm_project.io import write_json
from humanlm_project.official_judge import group
from humanlm_project.judge_profile import reasoning_evidence
from humanlm_project.training_reward import payload

def main():
 root=Path('/workspace/cs329h-research-p0-deepinfra');env=project_environment(root)
 os.environ['HUMANLM_OFFICIAL_UTILS']='/workspace/cs329h-research/runtime/recipe/humanlm/utils.py'
 control=Path('/workspace/p0-control');auth=json.loads((control/'stage.json').read_text())
 out=Path('/workspace/humanlm-cache/research/judge-probes/cerebras-group32-v1');out.mkdir(parents=True,exist_ok=True)
 if any(out.iterdir()):raise RuntimeError('Existing probe payload; do not duplicate paid calls')
 deadline=min(time.time()+300,auth['deadline_unix'])
 cfg=json.loads((root/'configs/training_judges.json').read_text())['training'].copy()
 cfg.update(upstream_provider='Cerebras',provider_slug='cerebras',quantization='fp16',input_usd_per_million=.35,output_usd_per_million=.75,timeout_seconds=40)
 candidates=[]
 for f in sorted((Path('/workspace/humanlm-cache/research/runs/research-com-native60-ossm-v1-a2-di')/'judge_raw').glob('*.json'),key=lambda f:f.stat().st_mtime):
  d=json.loads(f.read_text());resp=d.get('response',{});choices=resp.get('choices') or []
  if not choices or choices[0].get('finish_reason')!='stop':continue
  match=re.search(r'<\|The Start of Generated [^\n]+\|>\n(.*?)\n<\|The End of Generated',d['prompt'],re.S)
  if not match:continue
  n=len(json.loads(match[1]))
  if n!=4:continue
  try:scores=[x['score'] for x in group(choices[0]['message']['content'],n)]
  except Exception:continue
  candidates.append({'source':str(f),'prompt':d['prompt'],'baseline':scores,'baseline_latency':None,'prompt_sha256':hashlib.sha256(d['prompt'].encode()).hexdigest()})
 if len(candidates)<32:raise RuntimeError('Fewer than32 exact four-candidate successful source requests: '+str(len(candidates)))
 selected=[candidates[round(i*(len(candidates)-1)/31)] for i in range(32)]
 for i,x in enumerate(selected):x['index']=i
 upper=[((len(x['prompt'].encode())+1024)*.35+16384*.75)/1e6*1.06 for x in selected]
 if sum(upper)>1:raise RuntimeError('Worst-case reservations exceed probe1USD cap')
 ledger=Ledger(auth['ledger_path'],limit=100,reserve=0,strict_limit=True,max_entries=auth['max_api_requests'])
 for x,amount in zip(selected,upper):
  x['attempt_id']='cerebras-probe-'+uuid.uuid4().hex;ledger.reserve_cost(x['attempt_id'],amount,'judge')
 write_json(out/'manifest.json',{'source_count_four_unique_candidates':len(candidates),'selected':[{k:v for k,v in x.items() if k!='prompt'} for x in selected],'judge':cfg,'deadline_unix':deadline,'global_stage_id':auth['stage_id'],'probe_cap_usd':1,'worst_case_reserved_usd':sum(upper),'concurrency':8,'training_paused':True})
 print(json.dumps({'event':'STARTED','count':32,'concurrency':8,'worst_case_usd':sum(upper),'provider':'Cerebras','precision':'fp16','model':'openai/gpt-oss-120b','reasoning':'medium'}),flush=True)
 def one(x):
  start=time.monotonic();result={k:v for k,v in x.items() if k!='prompt'}
  try:
   if time.time()>=deadline:raise RuntimeError('Probe deadline reached')
   response=requests.post('https://openrouter.ai/api/v1/chat/completions',headers={'Authorization':'Bearer '+env['OPENROUTER_API_KEY']},json=payload(x['prompt'],cfg),timeout=(10,min(40,max(.1,deadline-time.time()))))
   data=response.json();write_json(out/f"raw-{x['index']:02d}.json",{'prompt':x['prompt'],'response':data,'request_config':cfg})
   result.update(http_status=response.status_code,model=data.get('model'),provider=data.get('provider'))
   usage=data.get('usage') or {};cost=usage.get('cost')
   if isinstance(cost,(int,float)) and math.isfinite(cost) and cost>=0:ledger.settle(x['attempt_id'],cost*1.06);result['usd']=cost*1.06
   elif response.status_code==429 and not data.get('id') and not usage:ledger.settle(x['attempt_id'],0);result['usd']=0
   if response.status_code!=200 or data.get('error'):raise RuntimeError('HTTP '+str(response.status_code))
   if data.get('provider')!='Cerebras' or data.get('model')!='openai/gpt-oss-120b':raise RuntimeError('Provider/model mismatch')
   evidence=reasoning_evidence(data);result['reasoning_evidence']=evidence
   if not evidence['verified']:raise RuntimeError('Reasoning evidence missing')
   if data['choices'][0]['finish_reason']!='stop':raise RuntimeError('Incomplete Judge response')
   result['scores']=[v['score'] for v in group(data['choices'][0]['message']['content'],4)];result['usage']=usage;result['ok']=True
  except Exception as exc:result['ok']=False;result['error_type']=type(exc).__name__;result['error']=str(exc)[:150]
  result['latency_s']=time.monotonic()-start;write_json(out/f"result-{x['index']:02d}.json",result);return result
 started=time.monotonic();results=[]
 with cf.ThreadPoolExecutor(max_workers=8) as pool:
  futures=[pool.submit(one,x) for x in selected]
  for future in cf.as_completed(futures):
   x=future.result();results.append(x);print(json.dumps({'event':'PROGRESS','done':len(results),'ok':sum(r['ok'] for r in results),'http_status':x.get('http_status'),'last_latency_s':round(x['latency_s'],3),'elapsed_s':round(time.monotonic()-started,3)}),flush=True)
 good=[x for x in results if x['ok']];lats=sorted(x['latency_s'] for x in good);diffs=[];pairs=pair_match=sign_match=exact=best_overlap=best_exact=0;zero_old=zero_new=0
 for x in good:
  a=x['baseline'];b=x['scores'];diffs.extend(bb-aa for aa,bb in zip(a,b));zero_old+=max(a)-min(a)<1e-8;zero_new+=max(b)-min(b)<1e-8
  ma=sum(a)/4;mb=sum(b)/4;sgn=lambda v:1 if v>1e-8 else (-1 if v< -1e-8 else 0)
  sign_match+=sum(sgn(aa-ma)==sgn(bb-mb) for aa,bb in zip(a,b));exact+=sum(abs(aa-bb)<1e-8 for aa,bb in zip(a,b))
  best_a={i for i in range(4) if abs(a[i]-max(a))<1e-8};best_b={i for i in range(4) if abs(b[i]-max(b))<1e-8};best_overlap+=bool(best_a&best_b);best_exact+=best_a==best_b
  for i in range(4):
   for j in range(i):pairs+=1;pair_match+=sgn(a[i]-a[j])==sgn(b[i]-b[j])
 summary={'count':32,'successful':len(good),'failed':32-len(good),'wall_s':time.monotonic()-started,'known_usd':sum(x.get('usd',0) for x in results),'max_reserved_usd':sum(upper),'latency_median_s':statistics.median(lats) if lats else None,'latency_p95_s':lats[int(.95*(len(lats)-1))] if lats else None,'latency_max_s':max(lats) if lats else None,'score_mae':statistics.mean(abs(x) for x in diffs) if diffs else None,'score_mean_shift':statistics.mean(diffs) if diffs else None,'candidate_exact_fraction':exact/(4*len(good)) if good else None,'pair_order_including_ties_agreement':pair_match/pairs if pairs else None,'centered_advantage_sign_agreement':sign_match/(4*len(good)) if good else None,'best_candidate_set_overlap_rate':best_overlap/len(good) if good else None,'best_candidate_set_exact_rate':best_exact/len(good) if good else None,'zero_variance_groups_old':zero_old,'zero_variance_groups_new':zero_new,'failures':[{k:x.get(k) for k in ['index','http_status','error_type','error']} for x in results if not x['ok']],'note':'Single replay per provider; provider/precision and stochastic differences not separately identified. No training resumed.'}
 write_json(out/'summary.json',summary);print('SUMMARY '+json.dumps(summary),flush=True)

if __name__=='__main__':main()
