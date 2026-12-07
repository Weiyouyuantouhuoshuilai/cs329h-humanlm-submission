"""Original group rubric and candidate IDs; bounded transport; no silent API failures."""
import asyncio,json,math,os,time,uuid
from pathlib import Path
from .protocol import ASSETS
from .budget import Ledger,api_ledger
from .io import read_json,append_jsonl,write_json,digest
def parse_group(raw,n):
    from .official_judge import group
    return group(raw,n)
def group_prompt(generations,ground_truth,extra_info,other_guidelines=None):
    messages=json.loads(extra_info["raw_prompt"]) if isinstance(extra_info["raw_prompt"],str) else extra_info["raw_prompt"]
    from .official_judge import context as official_context
    context=official_context(messages)
    state=extra_info["state_name"]
    guidelines=other_guidelines if other_guidelines is not None else (
        f"- If a {state} contains non-text content, unnecessary wrappers like XML-like markup, or is otherwise malformed, apply a penalty by multiplying its score by 0.5. If there are multiple {state}s, you should contrast them against each other to ensure that your evaluations are consistent and assign different scores to different generated {state}s.")
    candidates=f"<|The Start of Generated {state}s|>\n{json.dumps({i+1:g.strip() for i,g in enumerate(generations)},indent=2)}\n<|The End of Generated {state}s|>"
    return (ASSETS/"state_reward.txt").read_text().format(context=context,ground_truth=ground_truth,
        generations_text=candidates,other_guidelines=guidelines,state_name=state,state_desc=extra_info["state_desc"],num_generations=len(generations))
def payload(prompt,cfg):
    provider={"only":[cfg.get("provider_slug",cfg["upstream_provider"])],
        "allow_fallbacks":False,"require_parameters":True,
        "max_price":{"prompt":cfg["input_usd_per_million"],"completion":cfg["output_usd_per_million"]}}
    if cfg.get('quantization'):provider['quantizations']=[cfg['quantization']]
    value={"model":cfg["model"],"messages":[{"role":"user","content":prompt}],
           "max_tokens":cfg["max_tokens"],"stream":False,"transforms":[],"provider":provider}
    if cfg.get('reasoning_effort'):
        value['reasoning']={'effort':cfg['reasoning_effort']}
        if not cfg['model'].startswith('openai/gpt-5'):value['temperature']=cfg['temperature']
    else:value.update(temperature=cfg['temperature'],reasoning={'enabled':False})
    if cfg.get('group_json_schema'):
        import re
        matched=re.search(r'<\|The Start of Generated [^\n]+\|>\n(.*?)\n<\|The End of Generated',prompt,re.S)
        if not matched:raise ValueError('Group JSON schema requires original generated-candidate block')
        candidates=json.loads(matched[1])
        fields={'key_points':{'type':'string'}}
        fields.update({str(i):{'type':'object','properties':{'thought':{'type':'string'},'score':{'type':'number'}},'required':['thought','score'],'additionalProperties':False} for i in range(1,len(candidates)+1)})
        value['response_format']={'type':'json_schema','json_schema':{'name':'official_group_score','strict':True,'schema':{'type':'object','properties':fields,'required':list(fields),'additionalProperties':False}}}
    return value
def complete(prompt,cfg,task):
    if cfg.get("transport")=="anthropic_direct":
        from .closed_haiku_transport import complete as direct_complete
        return direct_complete(prompt,cfg,task)
    from .judge_profile import require_frozen_role
    if cfg.get('model')=='openai/gpt-oss-120b':require_frozen_role(cfg)
    deadline=float(os.environ.get('HUMANLM_EVALUATION_DEADLINE_UNIX','inf'))
    if time.time()>=deadline:
        from .budget import BudgetExceeded
        raise BudgetExceeded('Authorized Judge deadline reached')
    import requests
    out=Path(os.environ["HUMANLM_RUN_DIR"])
    ledger=api_ledger(out)
    upper=((len(prompt.encode())+1024)*cfg["input_usd_per_million"]+cfg["max_tokens"]*cfg["output_usd_per_million"])/1e6*cfg.get('fee_buffer',1.)
    attempt_id="judge-"+uuid.uuid4().hex;ledger.reserve_cost(attempt_id,upper,"judge");started=time.monotonic()
    append_jsonl(out/"judge_attempts.jsonl",{"attempt_id":attempt_id,"task":task,"reserved_usd":upper})
    from .api_throttle import acquire,reject,gate_path,RateLimitRejected
    model_key=cfg.get("canonical_model",cfg["model"])
    wait_seconds=acquire(gate_path(out),model_key,int(os.environ.get("HUMANLM_EVALUATION_RPM","240")) if cfg.get("model")=="openai/gpt-oss-120b" else (18 if "haiku" in model_key else None),deadline=deadline)
    started=time.monotonic()
    response=requests.post("https://openrouter.ai/api/v1/chat/completions",
        headers={"Authorization":"Bearer "+os.environ["OPENROUTER_API_KEY"]},
        json=payload(prompt,cfg),timeout=(min(15,max(.001,deadline-time.time())),min(cfg.get('timeout_seconds',90),max(.001,deadline-time.time()))))
    data=response.json();write_json(out/"judge_raw"/f"{attempt_id}.json",{"prompt":prompt,"response":data})
    if response.status_code==429 and not data.get("id") and not data.get("usage"):
        # Explicit gateway rejection before generation: no model tokens were executed.
        ledger.settle(attempt_id,0)
        reject(gate_path(out),model_key,str(data.get("error",{}).get("message","")),response.headers.get("Retry-After"))
        append_jsonl(out/"judge_rejections.jsonl",{"attempt_id":attempt_id,"task":task,"model":model_key,"http_status":429,"actual_usd":0})
        raise RateLimitRejected("Gateway429; shared model rate gate updated")
    if response.status_code!=200 or "error" in data:
        if response.status_code in (400,401,402,403,404):
            from .llm_gateway import GatewayAccessError
            raise GatewayAccessError(response.status_code,f"Judge access rejectedHTTP{response.status_code}; private raw preserved")
        raise RuntimeError(f"Judge HTTP {response.status_code}; see private raw")
    cost=float(data["usage"]["cost"])
    if not math.isfinite(cost) or cost<0:raise ValueError("Invalid reported API cost")
    ledger.settle(attempt_id,cost*cfg.get("fee_buffer",1.))
    if data.get("provider","").lower()!=cfg["upstream_provider"].lower() or data["model"] not in (cfg["model"],cfg["canonical_model"]):
        from .llm_gateway import GatewayAccessError
        raise GatewayAccessError(502,"Judge model/provider mismatch; stopped")
    from .judge_profile import reasoning_evidence
    evidence=reasoning_evidence(data)
    append_jsonl(out/"judge_metrics.jsonl",{"attempt_id":attempt_id,"task":task,"latency_seconds":time.monotonic()-started,
        "usage":data["usage"],"actual_usd":cost,"ledger_usd":cost*cfg.get("fee_buffer",1.),"rate_gate_wait_seconds":wait_seconds,"reasoning_evidence":evidence,"judge_config_sha256":digest(cfg)})
    if cfg.get("require_reasoning_evidence") and not evidence["verified"]:
        from .llm_gateway import GatewayAccessError
        raise GatewayAccessError(502,"Judge reasoning evidence missing; stopped")
    choice=data["choices"][0]
    if choice["finish_reason"]!="stop":raise RuntimeError("Judge incomplete; no fabricated reward")
    return choice["message"]["content"]
async def _official_metric_call(prompt,cfg,task,parse,max_retry=5):
    from .budget import BudgetExceeded
    from .llm_gateway import GatewayAccessError
    from .api_throttle import RateLimitRejected
    paid_attempt=0;rejections=0
    while paid_attempt<max_retry and rejections<10:
        try:
            raw=await asyncio.to_thread(complete,prompt,cfg,task)
            return parse(raw),raw
        except (BudgetExceeded,GatewayAccessError):raise
        except RateLimitRejected:
            rejections+=1
        except Exception:
            paid_attempt+=1
            if paid_attempt>=max_retry:raise
            await asyncio.sleep(1)
    raise RuntimeError('Bounded transport retries exhausted')
async def compute_batch_score(data_source,generations,ground_truth,extra_info,**kwargs):
    if not generations:return []
    cfg=read_json(os.environ['HUMANLM_JUDGES_CONFIG'])
    cfg=cfg['evaluation' if 'haiku' in kwargs.get('model','') else 'training']
    prompt=group_prompt(generations,ground_truth,extra_info,kwargs.get('other_guidelines'))
    result,raw=await _official_metric_call(prompt,cfg,extra_info['state_name'],lambda raw:parse_group(raw,len(generations)),kwargs.get('max_retry',5))
    values=[r['score'] for r in result]
    append_jsonl(Path(os.environ['HUMANLM_RUN_DIR'])/'group_metrics.jsonl',{
        'task':extra_info['state_name'],'candidate_count':len(values),'raw_reward_mean':sum(values)/len(values),
        'raw_reward_range':max(values)-min(values),'raw_zero_variance':max(values)==min(values),
        'length_denominator':'unique Judge candidates, not rollout count',
        'unique_candidate_words':[len(g.split()) for g in generations],
        'unique_candidate_words_mean':sum(len(g.split()) for g in generations)/len(generations)})
    return result


def response_state_prompt(generation,ground_truth,extra_info,config_path,other_guidelines=""):
    states=read_json(config_path)
    messages=json.loads(extra_info["raw_prompt"])
    from .official_judge import context as official_context
    context=official_context(messages)
    return (ASSETS/"state_reward_on_response.txt").read_text().format(
        context=context,ground_truth=ground_truth,generation_text=f"<|The Start of Generated Response|>\n{generation}\n<|The End of Generated Response|>",
        other_guidelines=other_guidelines,state_names=list(states),state_desc=json.dumps({k:v["desc"] for k,v in states.items()},indent=2))

async def compute_response_state_score(data_source,generation,ground_truth,extra_info,config_path,**kwargs):
    from .official_judge import states as parse_states
    states=list(read_json(config_path))
    prompt=response_state_prompt(generation,ground_truth,extra_info,config_path,kwargs.get("other_guidelines",""))
    cfg=read_json(os.environ["HUMANLM_JUDGES_CONFIG"])["evaluation"]
    scores,raw=await _official_metric_call(prompt,cfg,"response_states",lambda raw:parse_states(raw,states),kwargs.get("max_retry",5))
    out=Path(os.environ["HUMANLM_RUN_DIR"])
    append_jsonl(out/"validation_state_scores.jsonl",{"invocation":int(os.environ.get("HUMANLM_EXECUTION_ATTEMPT","0")),"sample_index":extra_info.get("index"),"generation_sha256":__import__("hashlib").sha256(generation.encode()).hexdigest(),"scores":scores,"latest_saved_checkpoint_at_scoring":(out/"latest_checkpointed_iteration.txt").read_text().strip()})
    return {**scores,"metrics_info":raw}
