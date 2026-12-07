"""RQ1 direct-state inference and existing-score diagnostics; separate from response-state alignment."""
import ast,hashlib,json,os,re,time,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(ROOT/'evaluation'))
from humanlm_project.io import digest,write_json,append_jsonl
from humanlm_project.protocol import STATES,STATE_CONFIG,CHAT_TEMPLATE,messages_for
from joint_runtime import read_jsonl
_EXPLICIT_PARSER=os.environ.get('HUMANLM_PARSER_SOURCE')
if _EXPLICIT_PARSER:
    PARSER=Path(_EXPLICIT_PARSER)
    if not PARSER.is_file():raise FileNotFoundError('Explicit pinned parser unavailable')
else:
    PARSER=next(p for p in [ROOT/'artifacts/training-bootstrap/runtime-v8/recipe/humanlm/reward_function.py',Path('/workspace/verl/recipe/humanlm/reward_function.py'),ROOT/'external/humanlm/humanlm/reward_function.py',ROOT/'external/humanlm/humanlm_train/verl-recipe-humanlm/humanlm/reward_function.py'] if p.exists())
_NATIVE_PARSE=None
def parse_state(raw,task):
    global _NATIVE_PARSE
    if _NATIVE_PARSE is None:
        nodes=[n for n in ast.parse(PARSER.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='parse_fields_strict_thinking']
        ns={'re':re,'Dict':dict,'List':list};exec(compile(ast.Module(body=nodes,type_ignores=[]),str(PARSER),'exec'),ns)
        _NATIVE_PARSE=ns['parse_fields_strict_thinking']
    fields=_NATIVE_PARSE(raw,[task]);value=fields.get(task,'').strip();strict=bool(value)
    if not value:
        value=raw.split('</think>')[-1].strip();clean=value.split(f'<{task}>')[-1].strip()
        if clean:value=clean
    return {'value':value,'strict_format_valid':strict,'validation_fallback_used':not strict}
def generate(manifest_path,gpu):
    os.environ.update(CUDA_VISIBLE_DEVICES=str(gpu),HUMANLM_COMPUTE_BACKEND='runpod',HUMANLM_CACHE_ROOT='/workspace/humanlm-cache',OMP_NUM_THREADS='4',TOKENIZERS_PARALLELISM='false',VLLM_CACHE_ROOT='/workspace/humanlm-cache/vllm',TORCHINDUCTOR_CACHE_DIR='/workspace/humanlm-cache/torchinductor')
    os.environ.pop('HUMANLM_MODAL_VOLUME',None)
    from transformers import AutoTokenizer
    from vllm import LLM,SamplingParams
    manifest=json.loads(Path(manifest_path).read_text());out=Path(manifest_path).parent;proto=json.loads((out.parent/'protocol.json').read_text());assert manifest['protocol_sha256']==digest(proto)
    reqs=read_jsonl(out/'generation_requests.jsonl');assert len(reqs)==3000 and digest(reqs)==manifest['requests_sha256'];model=manifest['model'];model_path=model['path']
    os.environ['HUMANLM_RUN_DIR']=str(out)
    tokenizer=AutoTokenizer.from_pretrained(model_path,local_files_only=True,trust_remote_code=False)
    llm=LLM(model=model_path,tokenizer=model_path,dtype='bfloat16',trust_remote_code=False,tensor_parallel_size=1,max_model_len=6144,gpu_memory_utilization=.8,max_num_seqs=32,max_num_batched_tokens=8192,seed=proto['decoding']['seed'],logits_processors=['humanlm_project.vllm_no_repeat:HumanLMNoRepeat'],enable_prefix_caching=True)
    existing={x['cache_key']:x for x in read_jsonl(out/'generations.jsonl')};started=time.monotonic()
    for task in STATES:
        tasks=[x for x in reqs if x['task']==task and x['cache_key'] not in existing]
        ids=tokenizer([x['prompt'] for x in tasks],add_special_tokens=False)['input_ids'] if tasks else []
        d=proto['decoding'];params=SamplingParams(n=1,temperature=d['temperature'],top_p=d['top_p'],top_k=d['top_k'],max_tokens=d['max_new_tokens'],seed=d['seed'],stop=[f'</{task}>'],include_stop_str_in_output=False,extra_args={'humanlm_no_repeat_ngram_size':4})
        for start in range(0,len(tasks),16):
            if time.time()>proto['deadline_unix']-120 or time.monotonic()-started>7200:raise RuntimeError('RQ1 generation time guard; preserve all completed rows')
            batch=tasks[start:start+16];tok=ids[start:start+16];allowed=[i for i,x in enumerate(tok) if len(x)<=5120]
            outputs=llm.generate([{'prompt_token_ids':tok[i]} for i in allowed],sampling_params=params,use_tqdm=False) if allowed else []
            values=dict(zip(allowed,outputs))
            for i,request in enumerate(batch):
                if i not in values:row={**request,'status':'input_too_long','technical_failure':True,'input_tokens':len(tok[i])}
                else:
                    z=values[i].outputs[0];raw=tokenizer.decode(z.token_ids,skip_special_tokens=True);row={**request,'status':'generated','raw_generation':raw,'parsed':parse_state(raw,task),'input_tokens':len(tok[i]),'output_tokens':len(z.token_ids),'finish_reason':z.finish_reason,'generation_sha256':hashlib.sha256(raw.encode()).hexdigest(),'model_identity':manifest['model_identity']}
                append_jsonl(out/'generations.jsonl',row);existing[request['cache_key']]=row
            print(json.dumps({'target':manifest['target'],'task':task,'records':len(existing),'requested':3000,'gpu':gpu}),flush=True)
    assert len(existing)==3000;result={'target':manifest['target'],'records':3000,'requested':3000,'gpu':gpu,'seconds':time.monotonic()-started,'judge_calls':0};write_json(out/'generation_result.json',result);print(json.dumps(result),flush=True);return result
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--manifest',required=True);p.add_argument('--gpu',type=int,required=True);a=p.parse_args();generate(a.manifest,a.gpu)
