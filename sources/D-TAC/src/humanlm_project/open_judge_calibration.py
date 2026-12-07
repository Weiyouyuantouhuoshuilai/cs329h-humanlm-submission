"""Replay fixed500 exact paid prompts against explicitly selected open Judges.
Raw payloads remain on the remote Volume. No policy inference or training.
"""
import collections, concurrent.futures, hashlib, json, math, os, random, statistics, threading, time, uuid
from pathlib import Path
from .io import read_json, read_jsonl, write_json, append_jsonl, digest
from .budget import BudgetExceeded
from .research_scoring import score_jobs, parse_result
from .research_endpoint_analysis import score_vectors, correlation
from .protocol import STATES

MODELS={
 'qwen32':{'model':'qwen/qwen3-32b','provider':'DeepInfra','provider_slug':'deepinfra','quantization':'fp8','input':.08,'output':.28,'reasoning':{'enabled':False}},
 'gptoss120':{'model':'openai/gpt-oss-120b','provider':'Crusoe','provider_slug':'crusoe','quantization':'bf16','input':.05,'output':.25,'reasoning':{'effort':'low'}},
}
REGISTRY={**MODELS,'qwen235':{'model':'qwen/qwen3-235b-a22b-2507','provider':'DeepInfra','provider_slug':'deepinfra','quantization':'fp8','input':.09,'output':.55,'reasoning':None}}
THINKING_MODELS={
 'qwen32_thinking':{**MODELS['qwen32'],'reasoning':{'enabled':True},'temperature':.6,'top_p':.95,'top_k':20,'min_p':0,'max_tokens':16384,'require_reasoning_evidence':True},
 'gptoss120_medium':{**MODELS['gptoss120'],'reasoning':{'effort':'medium'},'temperature':0,'max_tokens':16384,'require_reasoning_evidence':True},
}
THINKING_MODELS['qwen32_thinking']={'model': 'qwen/qwen3-32b', 'provider': 'SiliconFlow', 'provider_slug': 'siliconflow', 'quantization': 'fp8', 'input': 0.14, 'output': 0.57, 'reasoning': {'enabled': True}, 'temperature': 0.6, 'top_p': 0.95, 'top_k': 20, 'max_tokens': 16384, 'require_reasoning_evidence': True}
REGISTRY.update(THINKING_MODELS)
LABELS=['R','S_mean','D_mean']+['S_'+s for s in STATES]+['D_'+s for s in STATES]

class Account:
 def __init__(self,root,spec):
  self.root=Path(root);self.spec=spec;self.lock=threading.Lock()
  shared=spec.get('shared_budget_path')
  if shared and shared!='/workspace/humanlm-cache/research/open-judge-calibration-20261201/budget.json':raise PermissionError('Unexpected shared calibration ledger')
  self.path=Path(shared) if shared else self.root/'budget.json'
  if shared:
   if not self.path.is_file():raise BudgetExceeded('Existing shared ledger is required; never initialize extension at zero spend')
   prior=read_json(self.path)
   if prior['settled_api_usd']+1e-9<spec.get('initial_cumulative_settled_with_fee_buffer_usd',0) or prior['attempts']<spec.get('initial_cumulative_attempts',0):raise BudgetExceeded('Shared ledger predates frozen extension baseline')
  if not self.path.exists():write_json(self.path,{'cap':spec['cap_usd'],'compute_storage_reserved':spec.get('compute_storage_reserved_usd',1.5),'settled_api_usd':0.,'pending':{},'attempts':0})
 def reserve(self,key,amount):
  with self.lock:
   d=read_json(self.path)
   if time.time()>=self.spec['deadline_unix']:raise BudgetExceeded('Authorized stage deadline reached')
   committed=d['settled_api_usd']+sum(d['pending'].values())+d['compute_storage_reserved']
   if d['cap']!=self.spec['cap_usd'] or committed+amount>d['cap']:raise BudgetExceeded('Shared total budget cap reached')
   if d['attempts']>=self.spec.get('max_api_attempts',21000):raise BudgetExceeded('Finite API attempt cap reached')
   d['pending'][key]=amount;d['attempts']+=1;write_json(self.path,d)
 def settle(self,key,cost):
  with self.lock:
   d=read_json(self.path);upper=d['pending'][key]
   if not math.isfinite(cost) or cost<0:raise BudgetExceeded('Invalid actual cost')
   # Always record actual spend even when a provider violated the reservation.
   d['settled_api_usd']+=cost;del d['pending'][key];write_json(self.path,d)
   if cost>upper+1e-8:raise BudgetExceeded('Actual API cost exceeds reservation; stopped for reconciliation')
 def snapshot(self):
  with self.lock:
   d=read_json(self.path)
  d['committed_including_reservations']=d['settled_api_usd']+sum(d['pending'].values())+d['compute_storage_reserved'];return d

class Gate:
 def __init__(self,rpm):self.lock=threading.Lock();self.next=0.;self.interval=60/rpm;self.blocked=0.
 def wait(self,deadline):
  with self.lock:
   now=time.monotonic();target=max(now,self.next,self.blocked);self.next=target+self.interval
  delay=target-time.monotonic()
  if time.time()+max(delay,0)>=deadline:raise BudgetExceeded('Rate wait reaches deadline')
  if delay>0:time.sleep(delay)
 def cooldown(self,seconds):
  with self.lock:self.blocked=max(self.blocked,time.monotonic()+seconds)

def payload(prompt,cfg):
 return {'model':cfg['model'],'messages':[{'role':'user','content':prompt}],'temperature':cfg.get('temperature',0),'max_tokens':cfg.get('max_tokens',4096),**{k:cfg[k] for k in ('top_p','top_k','min_p') if k in cfg},**({'reasoning':cfg['reasoning']} if cfg.get('reasoning') is not None else {}),
  'provider':{'only':[cfg['provider_slug']],'allow_fallbacks':False,'require_parameters':True,'quantizations':[cfg['quantization']],
              'max_price':{'prompt':cfg['input'],'completion':cfg['output']}}}

def reasoning_evidence(data):
 usage=data.get('usage',{});details=usage.get('completion_tokens_details') or {}
 n=details.get('reasoning_tokens');message=data.get('choices',[{}])[0].get('message',{})
 textual=bool(message.get('reasoning') or message.get('reasoning_content') or message.get('reasoning_details'))
 return {'reported_reasoning_tokens':n,'has_reasoning_trace':textual,'verified':bool((isinstance(n,(int,float)) and n>0) or textual)}

def request_identity(job,cfg,repeat=False):
 return digest({'source_score_key':job['score_key'],'prompt_sha256':job['prompt_sha256'],'judge':cfg,'request':payload(job['prompt'],cfg),'repeat':repeat})

def prepare(source,out):
 attempts=collections.defaultdict(list)
 for a in read_jsonl(source/'api/judge_attempts.jsonl'):
  if '|' in a.get('task',''):attempts[a['task'].split('|',1)[1]].append(a['attempt_id'])
 jobs=[];reference={};samples=None;gens={}
 for model in ('Q','H'):
  base=source/'v500'/model;sm=read_json(base/'samples.json')
  if samples is not None and digest(samples)!=digest(sm):raise ValueError('Q/H panel mismatch')
  samples=sm;reference[model]=read_json(base/'combined_scores.json');gens[model]=read_jsonl(base/'generations.jsonl')
  oldjudge=reference[model][0]['score_identity']['judge']
  original=score_jobs(read_json(base/'manifest.json'),read_jsonl(base/'generation_requests.jsonl'),gens[model],samples,oldjudge)
  for job in original:
   ids=attempts.get(job['score_key'],[])
   if not ids:raise ValueError('No exact recorded prompt; do not silently rebuild protocol')
   raw=read_json(source/'api/judge_raw'/(ids[0]+'.json'))
   job['prompt']=raw['prompt'];job['policy']=model
   job['prompt_sha256']=hashlib.sha256(job['prompt'].encode()).hexdigest()
   jobs.append(job)
 if len(samples)!=500 or len(jobs)!=8000:raise ValueError('Expected both policies and complete fixed500')
 # Probe every metric, using alternating Q/H, then reuse those accepted records.
 probe=[]
 for mi,metric in enumerate(['response','response_states',*['direct_'+s for s in STATES]]):
  probe.append(next(j for j in jobs if j['metric']==metric and j['policy']==('Q' if mi%2==0 else 'H')))
 remaining=[j for j in jobs if j not in probe];random.Random(329).shuffle(remaining)
 jobs=probe+remaining
 metadata={'jobs':len(jobs),'samples':500,'source':str(source),'prompt_hashes_sha256':digest(sorted((j['score_key'],j['prompt_sha256']) for j in jobs)),
           'source_score_identity':'Recorded original Haiku requests; unchanged byte-for-byte user prompts',
           'manual_review':False,'no_policy_generation':True}
 write_json(out/'source_manifest.json',metadata)
 return jobs,reference,samples,gens

def ci(values,samples,field='user_id',draws=5000):
 import numpy as np
 groups=collections.defaultdict(list)
 for sid,v in values.items():groups[str(samples[sid][field])].append(v)
 units=list(groups.values())
 if len(units)<2:return None
 sums=np.array([sum(x) for x in units]);counts=np.array([len(x) for x in units]);rng=np.random.default_rng(329)
 indices=rng.integers(len(units),size=(draws,len(units)));boot=sums[indices].sum(1)/counts[indices].sum(1)
 return [float(x) for x in np.quantile(boot,[.025,.975])]

def repeat_statistics(repeats,primary,samples):
 first={m:score_vectors([x for x in primary if x['policy']==m],samples) for m in ('Q','H')}
 second={m:score_vectors([x for x in repeats if x['policy']==m],samples) for m in ('Q','H')}
 result={}
 for label in LABELS:
  ds=[second[m][sid][label]-first[m][sid][label] for m in ('Q','H') for sid in first[m] if label in first[m][sid] and label in second[m][sid]]
  result[label]={'n':len(ds),'mae':statistics.mean(abs(x) for x in ds) if ds else None,'exact_fraction':sum(abs(x)<1e-12 for x in ds)/len(ds) if ds else None,'mean_signed_difference':statistics.mean(ds) if ds else None,'max_abs_difference':max(map(abs,ds)) if ds else None,'policies':{}}
  for m in ('Q','H'):
   delta=[second[m][sid][label]-first[m][sid][label] for sid in first[m] if label in first[m][sid] and label in second[m][sid]]
   result[label]['policies'][m]={'n':len(delta),'mae':statistics.mean(abs(x) for x in delta) if delta else None,'exact_fraction':sum(abs(x)<1e-12 for x in delta)/len(delta) if delta else None,'mean_signed_difference':statistics.mean(delta) if delta else None,'primary_mean':statistics.mean(first[m][sid][label] for sid in first[m] if label in first[m][sid] and label in second[m][sid]) if delta else None,'repeat_mean':statistics.mean(second[m][sid][label] for sid in first[m] if label in first[m][sid] and label in second[m][sid]) if delta else None}
 return result

def compare(out,reference,samples,gens,models=None):
 models=MODELS if models is None else models
 metadata={s['sample_id']:s for s in samples}
 ref={m:score_vectors(reference[m],samples) for m in ('Q','H')};output={'analysis_revision':'open-judge-calibration-v2-matched-associations','models':{},'sample_count':500,'manual_review':False,
 'interpretation':'Agreement with Haiku on frozen validation outputs; no human validity, training-reward ranking, causal length effect, or future-policy generalization established',
 'screening_rules_predeclared':{'coverage_min':.99,'median_metric_spearman_min':.7,'individual_metric_spearman_flag_below':.5,'effect_margin_R_Smean_Dmean':.02,'effect_margin_dimensions':.03,
 'note':'Practical exploratory screening margins, not universal Judge-validity standards. CI fully inside margin supports endpoint-effect equivalence; otherwise inconclusive.'}}
 all_by={}
 lengths={m:{(g['sample_id'],g['task']):len(g['parsed']['value'].split()) for g in gens[m]} for m in ('Q','H')}
 for name in models:
  rows=read_jsonl(out/name/'scores.jsonl');by={m:score_vectors([x for x in rows if x['policy']==m],samples) for m in ('Q','H')}
  all_by[name]=by
  block={'accepted_jobs':len(rows),'expected_jobs':8000,'coverage':len(rows)/8000,'metrics':{},'length_diagnostics':{},'repeats':{}}
  for label in LABELS:
   entry={'policies':{}}
   for policy in ('Q','H'):
    pairs=[(ref[policy][sid][label],by[policy][sid][label]) for sid in metadata if label in ref[policy][sid] and label in by[policy][sid]]
    ds=[b-a for a,b in pairs]
    entry['policies'][policy]={**correlation(pairs),'reference_mean':statistics.mean(a for a,b in pairs) if pairs else None,
      'open_mean':statistics.mean(b for a,b in pairs) if pairs else None,'bias':statistics.mean(ds) if ds else None,'mae':statistics.mean(abs(x) for x in ds) if ds else None,
      'within_0p1_fraction':sum(abs(x)<=.1 for x in ds)/len(ds) if ds else None}
   ids=[sid for sid in metadata if all(label in table[sid] for table in [ref['Q'],ref['H'],by['Q'],by['H']])]
   rd={sid:ref['H'][sid][label]-ref['Q'][sid][label] for sid in ids};nd={sid:by['H'][sid][label]-by['Q'][sid][label] for sid in ids}
   dd={sid:nd[sid]-rd[sid] for sid in ids};margin=.02 if label in ('R','S_mean','D_mean') else .03
   u=ci(dd,metadata);p=ci(dd,metadata,'post_id')
   entry['endpoint_effect']={'common_four_way_n':len(ids),
      'haiku_Q_mean':statistics.mean(ref['Q'][sid][label] for sid in ids) if ids else None,
      'haiku_H_mean':statistics.mean(ref['H'][sid][label] for sid in ids) if ids else None,
      'open_Q_mean':statistics.mean(by['Q'][sid][label] for sid in ids) if ids else None,
      'open_H_mean':statistics.mean(by['H'][sid][label] for sid in ids) if ids else None,'haiku_H_minus_Q':statistics.mean(rd.values()) if ids else None,'open_H_minus_Q':statistics.mean(nd.values()) if ids else None,
      'difference_in_effect':statistics.mean(dd.values()) if ids else None,'user95':u,'post95':p,'haiku_delta_user95':ci(rd,metadata),'haiku_delta_post95':ci(rd,metadata,'post_id'),'open_delta_user95':ci(nd,metadata),'open_delta_post95':ci(nd,metadata,'post_id'),'margin':margin,
      'equivalence_supported_both_clusterings':bool(u and p and all(-margin<x<margin for x in [*u,*p])),
      'delta_correlation':correlation([(rd[sid],nd[sid]) for sid in ids]),
      'pair_ranking':{'nontied_haiku_n':sum(abs(rd[sid])>1e-12 for sid in ids),
       'nontied_haiku_winner_agreement':sum(rd[sid]*nd[sid]>0 for sid in ids if abs(rd[sid])>1e-12)/max(sum(abs(rd[sid])>1e-12 for sid in ids),1),
       'open_tie_fraction':sum(abs(nd[sid])<=1e-12 for sid in ids)/len(ids) if ids else None,
       'scope':'Q versus H scores elicited separately; not joint four-rollout training group scoring'}}
   block['metrics'][label]=entry
   task='response' if label=='R' or label.startswith('S') else label[2:] if label.startswith('D_') and label!='D_mean' else None
   if task:
    diagnostics={}
    for policy in ('Q','H'):
     pairs=[(math.log1p(lengths[policy][(sid,task)]),by[policy][sid][label]-ref[policy][sid][label]) for sid in metadata if label in ref[policy][sid] and label in by[policy][sid]]
     bins={}
     for low,high in [(0,15),(16,50),(51,100),(101,100000)]:
      ds=[by[policy][sid][label]-ref[policy][sid][label] for sid in metadata if label in ref[policy][sid] and label in by[policy][sid] and low<=lengths[policy][(sid,task)]<=high]
      bins[str(low)+'_'+str(high)]={'n':len(ds),'open_minus_haiku':statistics.mean(ds) if ds else None}
     diagnostics[policy]={'log_length_vs_score_residual':correlation(pairs),'word_bins':bins,'causal':False}
    block['length_diagnostics'][label]=diagnostics
  block['rq1_associations']={}
  for a,b in [('R','S_mean'),('R','D_mean'),('S_mean','D_mean')]+[('S_'+state,'D_'+state) for state in STATES]:
   association={}
   for policy in ('Q','H'):
    common=[sid for sid in metadata if all(k in ref[policy][sid] and k in by[policy][sid] for k in (a,b))]
    association[policy]={'haiku':correlation([(ref[policy][sid][a],ref[policy][sid][b]) for sid in common]),
                         'open':correlation([(by[policy][sid][a],by[policy][sid][b]) for sid in common])}
   common=[sid for sid in metadata if all(k in t[sid] for t in (ref['Q'],ref['H'],by['Q'],by['H']) for k in (a,b))]
   association['changes']={'haiku':correlation([(ref['H'][sid][a]-ref['Q'][sid][a],ref['H'][sid][b]-ref['Q'][sid][b]) for sid in common]),
    'open':correlation([(by['H'][sid][a]-by['Q'][sid][a],by['H'][sid][b]-by['Q'][sid][b]) for sid in common])}
   block['rq1_associations'][a+'_vs_'+b]=association
  block['accepted_by_metric']=dict(collections.Counter(x['metric'] for x in rows))
  block['repeats']=repeat_statistics(read_jsonl(out/name/'repeats.jsonl'),rows,samples)
  rhos=[v['policies'][p]['spearman'] for label,v in block['metrics'].items() if label not in ('S_mean','D_mean') for p in ('Q','H') if v['policies'][p]['spearman'] is not None]
  block['median_within_policy_metric_spearman']=statistics.median(rhos) if rhos else None
  block['screening_flags']={'coverage_below_99pct':block['coverage']<.99,'median_correlation_below_0p7':not rhos or statistics.median(rhos)<.7,
   'weak_correlation_dimensions':[(k,p) for k,v in block['metrics'].items() for p in ('Q','H') if v['policies'][p]['spearman'] is None or v['policies'][p]['spearman']<.5],
   'primary_effect_equivalence_inconclusive':[k for k in ('R','S_mean','D_mean','S_communication','D_communication','D_belief') if not block['metrics'][k]['endpoint_effect']['equivalence_supported_both_clusterings']]}
  output['models'][name]=block
 output['all_judge_common_panel']={}
 tables={'haiku':ref,**all_by}
 for label in LABELS:
  ids=[sid for sid in metadata if all(label in table[policy][sid] for table in tables.values() for policy in ('Q','H'))]
  output['all_judge_common_panel'][label]={'n':len(ids),'judges':{name:{'Q_mean':statistics.mean(table['Q'][sid][label] for sid in ids) if ids else None,'H_mean':statistics.mean(table['H'][sid][label] for sid in ids) if ids else None,'H_minus_Q':statistics.mean(table['H'][sid][label]-table['Q'][sid][label] for sid in ids) if ids else None} for name,table in tables.items()}}
 output['billing']={}
 api=read_jsonl(out/'api_metrics.jsonl');attempt_repeat={x['attempt_id']:x.get('repeat',False) for x in read_jsonl(out/'attempts.jsonl')}
 for name in models:
  chosen=[x for x in api if x['judge']==name]
  output['billing'][name]={'charged_calls':len(chosen),'actual_api_usd':sum(x['actual_api_usd'] for x in chosen),'primary_api_usd':sum(x['actual_api_usd'] for x in chosen if not attempt_repeat.get(x['attempt_id'],False)),'repeat_api_usd':sum(x['actual_api_usd'] for x in chosen if attempt_repeat.get(x['attempt_id'],False)),
   'input_tokens':sum(x['usage'].get('prompt_tokens',0) for x in chosen),'output_tokens_including_reasoning':sum(x['usage'].get('completion_tokens',0) for x in chosen),
   'mean_latency_seconds':statistics.mean(x['latency_seconds'] for x in chosen) if chosen else None,'providers':sorted(set(x.get('provider','') for x in chosen)),
   'error_reasons':dict(collections.Counter(x['reason'] for x in read_jsonl(out/name/'errors.jsonl')))}
  output['billing'][name]['provider_breakdown']={provider:{'charged_calls':len(z),'actual_api_usd':sum(x['actual_api_usd'] for x in z),'mean_latency_seconds':statistics.mean(x['latency_seconds'] for x in z),'median_latency_seconds':statistics.median(x['latency_seconds'] for x in z),'output_tokens_including_reasoning':sum(x['usage'].get('completion_tokens',0) for x in z)} for provider in sorted(set(x.get('provider','') for x in chosen)) for z in [[x for x in chosen if x.get('provider','')==provider]]}
 output['budget']=read_json(out/'budget.json');write_json(out/'comparison.json',output)
 lines=['# Open Judge fixed500 calibration','', 'No manual review. Reference=Haiku4.5. Same exact recorded prompts; no new policy generations.','', '|Judge|Metric|Haiku H-Q|Open H-Q|Effect difference|User95 difference|Post95 difference|n|','|---|---|---:|---:|---:|---|---|---:|']
 for name,b in output['models'].items():
  for metric,v in b['metrics'].items():
   e=v['endpoint_effect'];lines.append('|'+name+'|'+metric+'|'+str(e['haiku_H_minus_Q'])+'|'+str(e['open_H_minus_Q'])+'|'+str(e['difference_in_effect'])+'|'+str(e['user95'])+'|'+str(e['post95'])+'|'+str(e['common_four_way_n'])+'|')
 (out/'REPORT.md').write_text('\n'.join(lines)+'\n');return output

def audit_recorded_requests(source,out,models=None):
 models=MODELS if models is None else models
 # Original requests were already replayed against native upstream functions.
 # Here check all new accepted primary/repeated calls against those exact bytes.
 jobs,_,_,_=prepare(source,out);expected={j['score_key']:j for j in jobs}
 counts=collections.Counter();mismatches=[]
 for name,cfg in models.items():
  for filename in ('scores.jsonl','repeats.jsonl'):
   for row in read_jsonl(out/name/filename):
    job=expected[row['source_score_key']];saved=read_json(out/name/'raw'/(row['attempt_id']+'.json'))
    issues=[]
    if saved['request']!=payload(job['prompt'],cfg):issues.append('request_bytes_or_parameters')
    if cfg.get('require_reasoning_evidence') and not reasoning_evidence(saved['response'])['verified']:issues.append('missing_reasoning_evidence')
    if cfg.get('require_reasoning_evidence') and row['score_key']!=request_identity(job,cfg,filename=='repeats.jsonl'):issues.append('configuration_cache_identity')
    if row['prompt_sha256']!=job['prompt_sha256']:issues.append('prompt_hash')
    if any(row[k]!=v for k,v in [('policy',job['policy']),('sample_id',job['sample']['sample_id']),('metric',job['metric']),('task',job['generation']['task'])]):issues.append('sample_metric_policy_mapping')
    native=parse_result(saved['response']['choices'][0]['message']['content'],job)
    if native!=row['scores']:issues.append('native_score_reparse')
    if saved['response'].get('provider','').lower()!=cfg['provider'].lower() or saved['response'].get('model')!=cfg['model']:issues.append('response_provider_model')
    counts[name+'_'+filename]+=1
    if issues:mismatches.append({'judge':name,'kind':filename,'source_score_key':row['source_score_key'],'issues':issues})
 held=read_json(out/'budget.json')['pending'];uncertain=collections.Counter()
 audit_roots=[out]
 if (out/'retired_deepinfra').exists():audit_roots.append(out/'retired_deepinfra')
 frozen=read_json(out/'spec.json')
 if frozen.get('shared_budget_path'):audit_roots.append(Path(frozen['shared_budget_path']).parent)
 for aid in held:
  found=False
  for audit_root in audit_roots:
   for name in REGISTRY:
    p=audit_root/name/'raw'/(aid+'.json')
    if p.exists():
     raw=read_json(p);uncertain['http_'+str(raw['http_status'])]+=1;found=True;break
   if found:break
  if not found:uncertain['no_response_after_interruption_or_transport_failure']+=1
 result={'status':'passed' if not mismatches else 'mismatch','counts':dict(counts),'accepted_primary_and_repeat_calls_checked':sum(counts.values()),
         'mismatches':mismatches,'new_judge_calls':0,'checks':['every accepted request body equals original prompt plus frozen Judge parameters','sample/metric/policy identity','all native score reparses identical','response provider/model exact'],
         'unsettled_count':len(held),'unsettled_reserved_upper_usd':sum(held.values()),'unsettled_response_classes':dict(uncertain),
         'scope':'No manual semantic judgement. Verifies request/score identity, not which Judge is correct.'}
 write_json(out/'REQUEST_AND_SCORE_AUDIT.json',result);return result

def recover_sparse_jsonl(out):
 # A preempted Volume writer may leave NUL-only sparse gaps. Preserve the exact
 # original remotely; remove only NUL padding after validating every JSON row.
 recovered=[]
 for p in list(out.glob('*.jsonl'))+[f for directory in out.iterdir() if directory.is_dir() for f in directory.glob('*.jsonl')]:
  raw=p.read_bytes()
  if b'\x00' not in raw:continue
  cleaned=raw.replace(b'\x00',b'')
  for line in cleaned.decode('utf-8').splitlines():
   if line.strip():json.loads(line) # Refuse any non-padding corruption.
  backup=p.with_name(p.name+'.sparse-before-recovery')
  if backup.exists():raise RuntimeError('Repeated sparse corruption requires inspection: '+p.name)
  backup.write_bytes(raw);tmp=p.with_name(p.name+'.recovery-tmp');tmp.write_bytes(cleaned);os.replace(tmp,p)
  recovered.append({'file':str(p.relative_to(out)),'nul_padding_bytes':raw.count(b'\x00'),'backup':backup.name})
 if recovered:append_jsonl(out/'recovery_events.jsonl',{'time':time.time(),'type':'validated_NUL_padding_recovery','files':recovered})
 return recovered

def run(spec,volume,models=None):
 models=MODELS if models is None else models
 if any(k not in REGISTRY or v!=REGISTRY[k] for k,v in models.items()):raise PermissionError('Unknown Judge configuration')
 import requests
 thinking=list(models)==list(THINKING_MODELS)
 expected_cap=25 if thinking else 15
 if not spec.get('approved') or spec['cap_usd']!=expected_cap or spec['judges']!=list(models) or spec['manual_review'] is not False:raise PermissionError('Scope changed')
 if thinking and (spec.get('judge_configurations')!=models or spec.get('execution_status')!='authorized' or spec.get('panel_size')!=500 or spec.get('policies')!=['Q','H'] or spec.get('metrics')!=['R','S_six','D_six'] or spec.get('repeat_samples')!=50 or spec.get('new_policy_generation') is not False or spec.get('training') is not False):raise PermissionError('Thinking calibration scope/configuration mismatch')
 out=Path('/workspace/humanlm-cache/research')/spec['stage_id'];source=Path('/workspace/humanlm-cache/research/rq1-public-qh-20261130')
 out.mkdir(parents=True,exist_ok=True);volume.reload()
 recover_sparse_jsonl(out)
 if (out/'spec.json').exists() and read_json(out/'spec.json')!=spec:
  old=read_json(out/'spec.json');operational={'workers','rpm'}
  extension=spec.get('time_extension')
  if old.get('deadline_unix')!=spec.get('deadline_unix'):
   if not extension or extension.get('approved') is not True or extension['old_deadline_unix']!=old['deadline_unix'] or extension['new_deadline_unix']!=spec['deadline_unix'] or spec['deadline_unix']!=spec['created_unix']+4.5*3600 or spec['cap_usd']!=old['cap_usd']:raise PermissionError('Unapproved deadline or budget change')
   operational|={'deadline_unix','time_extension'}
   append_jsonl(out/'operational_changes.jsonl',{'time':time.time(),'reason':'User explicitly extended time only to4.5h; unchangedUSD25 cap','extension':extension})
  if old.get('max_api_attempts')!=spec.get('max_api_attempts'):
   before=old.get('max_api_attempts');after=spec.get('max_api_attempts')
   if not thinking or type(before) is not int or type(after) is not int or not before<after<=21000 or old['cap_usd']!=spec['cap_usd']:raise PermissionError('Attempt guard extension must be finite, same task scope and unchangedUSD25 cap')
   operational.add('max_api_attempts')
   append_jsonl(out/'operational_changes.jsonl',{'time':time.time(),'reason':'Finite retry guard includes retired-provider/transport attempts; nominal500/RSD scope and USD25 unchanged','old_max_attempts':before,'new_max_attempts':after})
  migration=spec.get('provider_migration')
  if old.get('judge_configurations')!=spec.get('judge_configurations'):
   if not migration or old.get('judge_configurations',{}).get('qwen32_thinking')!=migration['from'] or models['qwen32_thinking']!=migration['to']:raise PermissionError('Unapproved provider migration')
   before=migration['from'];after=migration['to']
   mutable={'provider','provider_slug','input','output','min_p'}
   if {k:v for k,v in before.items() if k not in mutable}!={k:v for k,v in after.items() if k not in mutable} or before.get('min_p')!=0 or after.get('provider')!='SiliconFlow' or old['judge_configurations']['gptoss120_medium']!=models['gptoss120_medium']:raise PermissionError('Migration changes model/decoding/scientific scope')
   archive=out/'retired_deepinfra';archive.mkdir(exist_ok=True)
   if (archive/'qwen32_thinking').exists():raise RuntimeError('Provider migration already archived; inspect before retry')
   os.rename(out/'qwen32_thinking',archive/'qwen32_thinking');write_json(archive/'spec.json',old)
   operational|={'judge_configurations','provider_migration'}
   append_jsonl(out/'operational_changes.jsonl',{'time':time.time(),'reason':'DeepInfra shared-pool persistent429; new SiliconFlow FP8 scores kept separate. Same weights/temp/top_p/top_k/max_tokens; unsupported min_p=0 omitted. All prior spend retained.','migration':migration})
  if {k:v for k,v in old.items() if k not in operational}!={k:v for k,v in spec.items() if k not in operational}:raise ValueError('Frozen scientific/budget calibration spec mismatch')
  append_jsonl(out/'operational_changes.jsonl',{'time':time.time(),'old_workers':old['workers'],'new_workers':spec['workers'],'old_rpm':old.get('rpm'),'new_rpm':spec.get('rpm'),'reason':'Adjust IO scheduling within same authorization, unchanged cap/deadline; cache and reservations retained'})
 write_json(out/'spec.json',spec);account=Account(out,spec);gate=Gate(spec.get('rpm',240));fatal=threading.Event()
 prior_cache_attempts=collections.Counter(x['cache_key'] for x in read_jsonl(out/'attempts.jsonl'))
 jobs,reference,samples,gens=prepare(source,out);status={'phase':'prepared','expected_each':8000,'updated_unix':time.time()};write_json(out/'status.json',status);volume.commit()
 def score(name,job,repeat=False):
  cfg=models[name];directory=out/name;directory.mkdir(exist_ok=True)
  cachekey=request_identity(job,cfg,repeat)
  result_path=directory/('repeats.jsonl' if repeat else 'scores.jsonl')
  remaining=min(2,max(0,5-prior_cache_attempts[cachekey])) if thinking else 2
  for attempt in range(remaining):
   if fatal.is_set():raise BudgetExceeded('Stopped after fatal budget/access/identity failure')
   gate.wait(spec['deadline_unix']);aid=uuid.uuid4().hex
   upper=1.1*((len(job['prompt'].encode())+1024)*cfg['input']+cfg.get('max_tokens',4096)*cfg['output'])/1e6
   account.reserve(aid,upper);body=payload(job['prompt'],cfg)
   append_jsonl(out/'attempts.jsonl',{'attempt_id':aid,'judge':name,'cache_key':cachekey,'source_score_key':job['score_key'],'repeat':repeat,'reserved_usd':upper})
   started=time.monotonic()
   try:
    response=requests.post('https://openrouter.ai/api/v1/chat/completions',headers={'Authorization':'Bearer '+os.environ['OPENROUTER_API_KEY']},json=body,timeout=(15,300 if thinking else 100))
    data=response.json();write_json(directory/'raw'/(aid+'.json'),{'request':body,'response':data,'http_status':response.status_code})
    if response.status_code!=200:
     if response.status_code in (400,401,402,403,404,429):account.settle(aid,0)
     if response.status_code==429:gate.cooldown(float(response.headers.get('retry-after','5')));raise ValueError('Provider429')
     if response.status_code in (400,401,402,403,404):fatal.set();raise BudgetExceeded('OpenRouter access/parameter rejection HTTP'+str(response.status_code)+'; raw retained remotely')
     raise ValueError('ProviderHTTP'+str(response.status_code))
    usage=data['usage'];cost=usage.get('cost')
    if cost is None:cost=(usage['prompt_tokens']*cfg['input']+usage['completion_tokens']*cfg['output'])/1e6
    account.settle(aid,float(cost)*1.06) # include conservative 6% purchase/fee cushion in stage spend
    append_jsonl(out/'api_metrics.jsonl',{'attempt_id':aid,'judge':name,'policy':job['policy'],'metric':job['metric'],'usage':usage,'actual_api_usd':float(cost),'budget_with_fee_cushion_usd':float(cost)*1.06,'latency_seconds':time.monotonic()-started,'provider':data.get('provider'),'model':data.get('model'),'finish_reason':data.get('choices',[{}])[0].get('finish_reason'),'reasoning_evidence':reasoning_evidence(data)})
    if data.get('provider','').lower()!=cfg['provider'].lower() or data.get('model')!=cfg['model']:
     fatal.set();raise BudgetExceeded('Provider/model identity mismatch; preserve evidence and stop')
    choice=data['choices'][0]
    if cfg.get('require_reasoning_evidence') and not reasoning_evidence(data)['verified']:
     fatal.set();raise BudgetExceeded('Thinking evidence missing; preserve raw response and stop before full scoring')
    if choice.get('finish_reason')!='stop':raise ValueError('Truncated/nonfinal Judge output')
    values=parse_result(choice['message']['content'],job)
    row={'score_key':cachekey,'source_score_key':job['score_key'],'sample_id':job['sample']['sample_id'],'policy':job['policy'],'task':job['generation']['task'],'metric':job['metric'],'status':'ok','scores':values,'judge':cfg,'prompt_sha256':job['prompt_sha256'],'attempt_id':aid}
    append_jsonl(result_path,row);return row
   except BudgetExceeded:fatal.set();raise
   except Exception as exc:
    append_jsonl(directory/'errors.jsonl',{'cache_key':cachekey,'source_score_key':job['score_key'],'attempt_id':aid,'attempt':attempt+1,'error_type':type(exc).__name__,'reason':str(exc)[:140],'repeat':repeat})
  append_jsonl(directory/'missing.jsonl',{'cache_key':cachekey,'source_score_key':job['score_key'],'repeat':repeat});return None
 def phase(name,**extra):
  status={'phase':name,'updated_unix':time.time(),'judges':{n:{'accepted':len(read_jsonl(out/n/'scores.jsonl')),'repeats':len(read_jsonl(out/n/'repeats.jsonl'))} for n in models},'budget':account.snapshot(),**extra}
  write_json(out/'status.json',status);volume.commit();print(json.dumps(status),flush=True)
 try:
  # One writer per whole stage; unknown reservations survive failures rather than being reset.
  import fcntl
  lock=(out/'run.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  for name in models:
   known={x['source_score_key'] for x in read_jsonl(out/name/'scores.jsonl')}
   phase('probing',judge=name)
   for job in jobs[:8]:
    if job['score_key'] not in known:score(name,job)
   probe_rows=[x for x in read_jsonl(out/name/'scores.jsonl') if x['source_score_key'] in {j['score_key'] for j in jobs[:8]}]
   if len(probe_rows)<(8 if thinking else 7) or not any(x['metric']=='response_states' for x in probe_rows):raise RuntimeError('Probe scoring/parse failure; inspect before spending on full panel')
   phase('probe_passed',judge=name,probe_accepted=len(probe_rows),thinking_evidence_required=bool(models[name].get('require_reasoning_evidence')))
  tasks=[]
  for name in models:
   known={x['source_score_key'] for x in read_jsonl(out/name/'scores.jsonl')}
   tasks.extend((name,j,False) for j in jobs if j['score_key'] not in known)
  random.Random(329).shuffle(tasks);phase('scoring',remaining_jobs=len(tasks))
  with concurrent.futures.ThreadPoolExecutor(max_workers=spec['workers']) as pool:
   futures=[pool.submit(score,*t) for t in tasks]
   for i,f in enumerate(concurrent.futures.as_completed(futures),1):
    try:f.result()
    except BaseException:
     fatal.set()
     for pending in futures:pending.cancel()
     raise
    if i%min(100,max(1,len(tasks)//10))==0:phase('scoring',completed_this_pass=i,total_this_pass=len(tasks))
  phase('repeat_scoring')
  chosen=set(s['sample_id'] for s in sorted(samples,key=lambda s:digest(s['sample_id']))[:50])
  tasks=[]
  for name in models:
   known={x['source_score_key'] for x in read_jsonl(out/name/'repeats.jsonl')};accepted={x['source_score_key'] for x in read_jsonl(out/name/'scores.jsonl')}
   tasks.extend((name,j,True) for j in jobs if j['sample']['sample_id'] in chosen and j['score_key'] in accepted and j['score_key'] not in known)
  random.Random(330).shuffle(tasks)
  with concurrent.futures.ThreadPoolExecutor(max_workers=spec['workers']) as pool:
   futures=[pool.submit(score,*task) for task in tasks]
   for i,future in enumerate(concurrent.futures.as_completed(futures),1):
    try:future.result()
    except BaseException:
     fatal.set()
     for pending in futures:pending.cancel()
     raise
    if i%min(100,max(1,len(tasks)//10))==0:phase('repeat_scoring',completed_this_pass=i,total_this_pass=len(tasks))
  phase('analyzing');recover_sparse_jsonl(out);write_json(out/'budget.json',account.snapshot());result=compare(out,reference,samples,gens,models=models)
  if thinking:
   result['request_audit']=audit_recorded_requests(source,out,models=models);write_json(out/'comparison.json',result)
   if result['request_audit']['mismatches']:raise RuntimeError('Final request/configuration/native parser audit mismatch')
  phase('completed');return result
 except BaseException as exc:
  fatal.set();phase('stopped',error_type=type(exc).__name__,reason=str(exc)[:250])
  # Partial scores still support a clearly labelled interim comparison.
  try:write_json(out/'budget.json',account.snapshot());compare(out,reference,samples,gens,models=models);volume.commit()
  except Exception:pass
  raise
