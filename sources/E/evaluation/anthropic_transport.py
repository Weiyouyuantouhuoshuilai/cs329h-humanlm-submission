"""Pinned Haiku Messages API transport; costs share each evaluation job ledger."""
import os,time,uuid,math
from pathlib import Path
import requests
from humanlm_project.budget import Ledger,api_ledger
from humanlm_project.io import write_json,append_jsonl
from humanlm_project.api_throttle import acquire,reject,gate_path,RateLimitRejected
from humanlm_project.llm_gateway import GatewayAccessError
MODEL="claude-haiku-4-5-20251001"
def payload(prompt,cfg):
    if cfg["canonical_model"]!="anthropic/claude-4.5-haiku-20251001":raise ValueError("Unapproved direct Judge snapshot")
    return {"model":MODEL,"messages":[{"role":"user","content":prompt}],"max_tokens":cfg["max_tokens"],"temperature":cfg["temperature"],"stream":False}
def usage_cost(usage,cfg):
    if usage.get("cache_creation_input_tokens",0) or usage.get("cache_read_input_tokens",0):raise RuntimeError("Unexpected caching; reconcile before proceeding")
    cost=(usage["input_tokens"]*cfg["input_usd_per_million"]+usage["output_tokens"]*cfg["output_usd_per_million"])/1e6
    if not math.isfinite(cost) or cost<0:raise ValueError("Invalid Anthropic token cost")
    return cost
def complete(prompt,cfg,task):
    if time.time()>=float(os.environ.get("HUMANLM_EVALUATION_DEADLINE_UNIX","inf")):
        from humanlm_project.budget import BudgetExceeded
        raise BudgetExceeded("Authorized24h evaluation deadline reached")
    out=Path(os.environ["HUMANLM_RUN_DIR"])
    ledger=api_ledger(out)
    upper=((len(prompt.encode())+1024)*cfg["input_usd_per_million"]+cfg["max_tokens"]*cfg["output_usd_per_million"])/1e6
    key="anthropic-"+uuid.uuid4().hex;ledger.reserve_cost(key,upper,"judge_direct")
    append_jsonl(out/"judge_attempts.jsonl",{"attempt_id":key,"task":task,"transport":"anthropic_direct","reserved_usd":upper})
    wait=acquire(gate_path(out),"direct/"+MODEL,int(os.environ.get("HUMANLM_EVALUATION_RPM","60")));started=time.monotonic()
    response=requests.post("https://api.anthropic.com/v1/messages",headers={"x-api-key":os.environ["ANTHROPIC_API_KEY"],"anthropic-version":"2023-06-01"},json=payload(prompt,cfg),timeout=(15,90))
    data=response.json();headers={k:v for k,v in response.headers.items() if k.startswith("anthropic-ratelimit") or k=="retry-after"}
    write_json(out/"judge_raw"/f"{key}.json",{"prompt":prompt,"response":data,"transport":"anthropic_direct","rate_limit_headers":headers})
    if response.status_code!=200:
        if response.status_code in (400,401,402,403,404,429):ledger.settle(key,0)
        if response.status_code==429:
            reject(gate_path(out),"direct/"+MODEL,str(data.get("error",{}).get("message","")),response.headers.get("retry-after"))
            raise RateLimitRejected("Anthropic429; shared gate updated")
        if response.status_code in (400,401,402,403,404):raise GatewayAccessError(response.status_code,"Anthropic access rejected; private raw preserved")
        raise RuntimeError(f"AnthropicHTTP{response.status_code}; private raw preserved")
    cost=usage_cost(data["usage"],cfg);ledger.settle(key,cost)
    if data.get("model")!=MODEL:raise RuntimeError("Anthropic Judge snapshot mismatch")
    append_jsonl(out/"judge_metrics.jsonl",{"attempt_id":key,"task":task,"transport":"anthropic_direct","model":data["model"],"latency_seconds":time.monotonic()-started,"rate_gate_wait_seconds":wait,"usage":data["usage"],"actual_usd":cost,"rate_limit_headers":headers})
    if data.get("stop_reason")!="end_turn":raise RuntimeError("Incomplete Anthropic output; no fabricated score")
    return "".join(block.get("text","") for block in data["content"] if block["type"]=="text")
