"""Authenticate W&B and optionally write one private numeric CPU preflight run."""
import argparse,base64,json,os,sys,time,urllib.request,urllib.error
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from humanlm_project.credentials import load_project_env
from humanlm_project.io import write_json
p=argparse.ArgumentParser();p.add_argument("--write-test",action="store_true");a=p.parse_args()
env=load_project_env(ROOT,required=("WANDB_API_KEY",))
entity=env.get("WANDB_ENTITY");project=env.get("WANDB_PROJECT","cs329h-humanlm")
if not entity:raise RuntimeError("Select WANDB_ENTITY in project .env first")
base=env.get("WANDB_BASE_URL","https://api.wandb.ai")
def graphql(query):
    req=urllib.request.Request(base.rstrip("/")+"/graphql",data=json.dumps({"query":query}).encode(),headers={"Authorization":"Basic "+base64.b64encode(("api:"+env["WANDB_API_KEY"]).encode()).decode(),"Content-Type":"application/json","User-Agent":"W&B Public Client 0.31.2","Use-Admin-Privileges":"true"})
    try:
        with urllib.request.urlopen(req,timeout=20) as response:result=json.load(response)
    except urllib.error.HTTPError as exc:
        result=json.loads(exc.read());raise RuntimeError("W&B query failed: "+str([v.get("message") for v in result.get("errors",[])])) from None
    if result.get("errors"):raise RuntimeError("W&B GraphQL rejected request")
    return result["data"]
identity=graphql("query { viewer { username } }")
if not identity.get("viewer"):raise RuntimeError("W&B did not return an authenticated identity")
q="query { project(name: "+json.dumps(project)+", entityName: "+json.dumps(entity)+") { name access } }"
info=graphql(q)["project"]
if info is None and a.write_test:
    info=graphql("mutation { upsertModel(input: { name: "+json.dumps(project)+", entityName: "+json.dumps(entity)+", access: "+json.dumps("PRIVATE")+" }) { model { name access } } }")["upsertModel"]["model"]
if a.write_test and (not info or info.get("access")!="PRIVATE"):raise RuntimeError("Refusing to log outside a verified private project")
report={"checked_at_utc":datetime.now(timezone.utc).isoformat(),"identity":identity["viewer"],"entity":entity,"project":project,"project_access":info.get("access") if info else None,"authenticated":True,"write_test":a.write_test,"gpu_requested":False,"modal_cpu_started":False,"private_project_url":"https://wandb.ai/"+entity+"/"+project,"remote_secret_injection_tested":False}
if a.write_test:
    import wandb
    from humanlm_project.wandb_support import verify_private_project
    os.environ.update(WANDB_BASE_URL=base,WANDB_MODE="online",WANDB_DISABLE_CODE="true",WANDB_LOG_MODEL="false",WANDB_WATCH="false",WANDB_SILENT="true")
    target=ROOT/"artifacts/opinion-joint-eight-bootstrap/wandb-local-probe";target.mkdir(parents=True,exist_ok=True)
    verify_private_project(wandb,entity,project)
    run=wandb.init(entity=entity,project=project,id="access-probe-20261128",name="CPU access preflight",job_type="preflight",resume="allow",dir=str(target),config={"preflight":True,"gpu_requested":False,"raw_data_uploaded":False},settings=wandb.Settings(init_timeout=20,disable_code=True,disable_git=True,x_disable_stats=True,console="off"))
    check_unix=time.time()
    run.log({"preflight/connected":1,"preflight/gpu_requested":0,"preflight/check_unix":check_unix})
    report["run_url"]=run.url;run.finish()
    # Verify fresh server history; materialized summary and SDK caches can lag behind filestream ingestion.
    probe_query="query { project(name: "+json.dumps(project)+", entityName: "+json.dumps(entity)+") { run(name: "+json.dumps("access-probe-20261128")+") { history } } }"
    report["online_summary_readback"]=False
    for attempt in range(5):
        raw_history=graphql(probe_query)["project"]["run"]["history"]
        history=[json.loads(row) if isinstance(row,str) else row for row in raw_history]
        if any(row.get("preflight/connected")==1 and abs(row.get("preflight/check_unix",0)-check_unix)<1e-5 for row in history):
            report["online_summary_readback"]=True
            break
        if attempt<4:time.sleep(1)
    report["sdk_version"]=wandb.__version__
    if not report["online_summary_readback"]:raise RuntimeError("W&B preflight metric was not read back")
write_json(ROOT/"artifacts/opinion-joint-eight-bootstrap/wandb_access_preflight.json",report)
print(json.dumps(report,ensure_ascii=False,indent=2))
