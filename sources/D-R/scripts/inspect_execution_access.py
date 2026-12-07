"""Read-only account preflight. No remote compute, model calls or secret output."""
import asyncio,base64,json,time,urllib.request,urllib.error
from datetime import datetime,timezone
from pathlib import Path
from google.protobuf.json_format import MessageToDict
from google.protobuf.empty_pb2 import Empty
from google.protobuf.timestamp_pb2 import Timestamp
from modal.client import _Client
from modal_proto import api_pb2
from humanlm_project.credentials import load_project_env
from humanlm_project.io import write_json
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"artifacts/opinion-joint-eight-bootstrap"

def query(url,key,body=None,basic=False):
    auth="Basic "+base64.b64encode(("api:"+key).encode()).decode() if basic else "Bearer "+key
    req=urllib.request.Request(url,data=json.dumps(body).encode() if body else None,headers={"Authorization":auth,"Content-Type":"application/json","Cache-Control":"no-cache","User-Agent":"cs329h-local-readonly-preflight"})
    if basic:
        req.add_header("User-Agent","W&B Public Client 0.23.0")
        req.add_header("Use-Admin-Privileges","true")
    try:
        with urllib.request.urlopen(req,timeout=20) as res:return res.status,json.load(res)
    except urllib.error.HTTPError as exc:return exc.code,{"http_error":True}
    except Exception as exc:return None,{"exception_type":type(exc).__name__}

async def main():
    env=load_project_env(ROOT,required=("MODAL_TOKEN_ID","MODAL_TOKEN_SECRET","OPENROUTER_API_KEY"))
    result={"checked_at_utc":datetime.now(timezone.utc).isoformat(),"remote_compute_started":False,"llm_calls":0}
    client=await _Client.from_env()
    async def rpc(name,request):
        try:return MessageToDict(await getattr(client._stub,name)(request),preserving_proto_field_name=True)
        except Exception as exc:return {"error_type":type(exc).__name__}
    names=["TokenInfoGet","WorkspaceSettings","EnvironmentList","AppList","WorkspaceBillingRates","WorkspaceBillingSummary"]
    billing_start=Timestamp();billing_start.FromDatetime(datetime.now(timezone.utc).replace(day=1,hour=0,minute=0,second=0,microsecond=0))
    reqs=[api_pb2.TokenInfoGetRequest(),Empty(),Empty(),api_pb2.AppListRequest(environment_name="main"),api_pb2.WorkspaceBillingRatesRequest(),api_pb2.WorkspaceBillingSummaryRequest(start_timestamp=billing_start)]
    responses=await asyncio.gather(*(rpc(n,q) for n,q in zip(names,reqs)))
    raw=dict(zip(names,responses))
    token=raw["TokenInfoGet"]
    result["modal"]={"workspace_id":token.get("workspace_id"),"workspace_name":token.get("workspace_name"),"settings":raw["WorkspaceSettings"],"environments":raw["EnvironmentList"],"apps":raw["AppList"],"billing_rates":raw["WorkspaceBillingRates"],"billing_summary":raw["WorkspaceBillingSummary"],"quota_in_sdk":"not_exposed"}
    # API responses below contain no secrets in the whitelisted fields we retain.
    status,data=query("https://openrouter.ai/api/v1/key",env["OPENROUTER_API_KEY"])
    fields=("limit","limit_remaining","usage","usage_daily","usage_weekly","usage_monthly","is_free_tier","rate_limit","limit_reset")
    result["openrouter"]={"http_status":status,**{k:data.get("data",{}).get(k) for k in fields if k in data.get("data",{})}}
    credit_status,credit_data=query("https://openrouter.ai/api/v1/credits",env["OPENROUTER_API_KEY"])
    result["openrouter"]["account_credits_query_status"]=credit_status
    result["openrouter"]["account_credits"]={k:credit_data.get("data",{}).get(k) for k in ("total_credits","total_usage") if k in credit_data.get("data",{})}
    key=env.get("WANDB_API_KEY") or env.get("WANDB_TOKEN")
    result["wandb"]={"credential_present":bool(key),"entity_configured":bool(env.get("WANDB_ENTITY")),"project_configured":bool(env.get("WANDB_PROJECT")),"base_url":env.get("WANDB_BASE_URL","https://api.wandb.ai")}
    if key:
        status,data=query(result["wandb"]["base_url"].rstrip("/")+"/graphql",key,{"query":"query { viewer { username } }"},basic=True)
        result["wandb"].update(http_status=status,viewer=data.get("data",{}).get("viewer"),graphql_error=bool(data.get("errors")),authenticated=bool(data.get("data",{}).get("viewer")))
    OUT.mkdir(parents=True,exist_ok=True);write_json(OUT/"account_access_preflight.json",result)
    print(json.dumps({"modal_workspace":result["modal"]["workspace_name"],"environment_response":raw["EnvironmentList"],"app_response":raw["AppList"],"billing_summary":raw["WorkspaceBillingSummary"],"rates_file":str(OUT/"account_access_preflight.json"),"openrouter":result["openrouter"],"wandb":result["wandb"]},ensure_ascii=False,indent=2))
if __name__=="__main__":asyncio.run(main())
