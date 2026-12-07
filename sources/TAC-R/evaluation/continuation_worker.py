"""Shared frozen decoder for response and direct-state evaluation; no Judge calls."""
import hashlib,json,os,time,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'evaluation')]
from humanlm_project.io import read_json,write_json,append_jsonl,digest
from joint_runtime import read_jsonl,native_response
from rq1_direct import parse_state,PARSER
def generate(manifest_path,volume=None,*,batch_size=16):
 from transformers import AutoTokenizer
 from vllm import LLM,SamplingParams
 p=Path(manifest_path);out=p.parent;m=read_json(p);reqs=read_jsonl(out/'generation_requests.jsonl');assert digest(reqs)==m['requests_sha256']
 assert len(reqs)==m['request_count'] and len({q['cache_key'] for q in reqs})==len(reqs)
 if time.time()>m['deadline_unix']-120:raise RuntimeError('Evaluation deadline before model load')
 old_rows=read_jsonl(out/'generations.jsonl');expected={q['cache_key']:q for q in reqs}
 if len({g['cache_key'] for g in old_rows})!=len(old_rows):raise ValueError('Duplicate generation cache rows')
 for g in old_rows:
  q=expected.get(g['cache_key'])
  if q is None or any(g.get(k)!=v for k,v in q.items()):raise ValueError('Stale/cross-model generation cache')
  if g.get('status')=='generated' and hashlib.sha256(g['raw_generation'].encode()).hexdigest()!=g['generation_sha256']:raise ValueError('Cached generation corruption')
 if len(old_rows)==len(reqs):
  result={'records':len(old_rows),'judge_calls':0,'cache_only':True};write_json(out/'generation_result.json',result);return result
 os.environ['HUMANLM_RUN_DIR']=str(out);tok=AutoTokenizer.from_pretrained(m['model']['path'],local_files_only=True,trust_remote_code=False)
 llm=LLM(model=m['model']['path'],tokenizer=m['model']['path'],dtype='bfloat16',trust_remote_code=False,tensor_parallel_size=1,max_model_len=6144,gpu_memory_utilization=.8,max_num_seqs=max(32,batch_size),max_num_batched_tokens=8192,seed=0,logits_processors=['humanlm_project.vllm_no_repeat:HumanLMNoRepeat'],enable_prefix_caching=True)
 old={x['cache_key']:x for x in read_jsonl(out/'generations.jsonl')};started=time.monotonic()
 for task in ['response','stance','emotion','belief','value','goal','communication']:
  todo=[q for q in reqs if q['task']==task and q['cache_key'] not in old]
  encoded=tok([q['prompt'] for q in todo],add_special_tokens=False)['input_ids'] if todo else []
  d=m['decoding'];params=SamplingParams(n=1,temperature=d['temperature'],top_p=d['top_p'],top_k=d['top_k'],max_tokens=d['max_new_tokens'],seed=d['seed'],stop=['</'+task+'>'],include_stop_str_in_output=False,extra_args={'humanlm_no_repeat_ngram_size':4})
  for start in range(0,len(todo),batch_size):
   if time.time()>m['deadline_unix']-120 or time.monotonic()-started>7000:raise RuntimeError('Evaluation deadline; preserve outputs')
   batch=todo[start:start+batch_size];ids=encoded[start:start+batch_size];ok=[i for i,x in enumerate(ids) if len(x)<=5120];outputs=llm.generate([{'prompt_token_ids':ids[i]} for i in ok],sampling_params=params,use_tqdm=False) if ok else [];values=dict(zip(ok,outputs))
   for i,q in enumerate(batch):
    if i not in values:z={**q,'status':'input_ineligible' if m.get('evaluation_backend')=='modal' else 'input_too_long','technical_failure':False if m.get('evaluation_backend')=='modal' else True,'input_tokens':len(ids[i])}
    else:
     v=values[i].outputs[0];raw=tok.decode(v.token_ids,skip_special_tokens=True);parsed=native_response(raw,PARSER) if task=='response' else parse_state(raw,task);z={**q,'status':'generated','raw_generation':raw,'parsed':parsed,'input_tokens':len(ids[i]),'output_tokens':len(v.token_ids),'finish_reason':v.finish_reason,'stop_reason':getattr(v,'stop_reason',None),'generation_sha256':hashlib.sha256(raw.encode()).hexdigest()}
    append_jsonl(out/'generations.jsonl',z);old[q['cache_key']]=z
   progress={'target':m['target'],'task':task,'records':len(old),'requested':len(reqs),'updated_unix':time.time()}
   write_json(out/'generation_progress.json',progress)
   if volume:volume.commit()
   print(json.dumps(progress),flush=True)
 assert len(old)==len(reqs);result={'records':len(old),'seconds':time.monotonic()-started,'judge_calls':0};write_json(out/'generation_result.json',result)
 if volume:volume.commit()
 return result
