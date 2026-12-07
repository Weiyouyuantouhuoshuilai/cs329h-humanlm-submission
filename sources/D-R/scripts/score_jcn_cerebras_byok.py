"""Independent BYOK evaluation lane; reuse generations, never mix score identities."""
import os,sys,json,pathlib,time,uuid,subprocess
C=pathlib.Path('/workspace/jcn-control');sys.path.insert(0,str(C))
import jcn_common as common
common.setup()
from humanlm_project.io import read_json,write_json,append_jsonl,digest
from humanlm_project.budget import Ledger,api_ledger,BudgetExceeded
from humanlm_project.api_throttle import acquire,reject,gate_path,RateLimitRejected
from humanlm_project.llm_gateway import GatewayAccessError
import humanlm_project.training_reward as native
import humanlm_project.judge_profile as profiles
from byok_reference_helpers import inline_identity,verify_byok,accounted_cost
DATA=common.DATA;FAST=DATA/'cerebras-evaluation';FAST.mkdir(exist_ok=True)
original_profiles=profiles.frozen_judges(common.R)
CFG={k:v for k,v in original_profiles['training'].items() if k!='group_json_schema'}
CFG.update(timeout_seconds=300)
PROFILE='humanlm-gptoss120-medium-cerebras-byok-eval-v1'
write_json(C/'CEREBRAS_EVAL_PROFILE.json',{'protocol_id':PROFILE,'evaluation':CFG,'original_rubric_and_parser':True,'model_outputs_reused':True,'initial_pacing_rpm':120,'lane_cap_usd':25,'global_cap_not_reset':True})
def complete(prompt,cfg,task):
    import requests
    if digest(cfg)!=digest(CFG):raise ValueError('Unexpected BYOK evaluation configuration')
    deadline=float(os.environ['HUMANLM_EVALUATION_DEADLINE_UNIX'])
    if time.time()>=deadline:raise BudgetExceeded('Original evaluation deadline reached')
    out=pathlib.Path(os.environ['HUMANLM_RUN_DIR']);global_ledger=api_ledger(out)
    lane=Ledger(FAST/'api_budget.json',limit=25,reserve=0,strict_limit=True,max_entries=25000)
    upper=2*((len(prompt.encode())+1024)*cfg['input_usd_per_million']+cfg['max_tokens']*cfg['output_usd_per_million'])/1e6*1.06
    aid='byok-eval-'+uuid.uuid4().hex
    allocation=read_json(FAST/'allocation.json')
    if allocation['stage_id']!=read_json(C/'stage.json')['stage_id']:raise BudgetExceeded('Different stage allocation')
    lane.reserve_cost(aid,upper,'judge')
    append_jsonl(out/'judge_attempts.jsonl',{'attempt_id':aid,'task':task,'reserved_usd':upper})
    wait=acquire(gate_path(out),cfg['model'],120,deadline=deadline);start=time.monotonic()
    r=requests.post('https://openrouter.ai/api/v1/chat/completions',headers={'Authorization':'Bearer '+os.environ['OPENROUTER_API_KEY_BYOK']},json=native.payload(prompt,cfg),timeout=(15,min(300,max(.001,deadline-time.time()))))
    d=r.json();write_json(out/'judge_raw'/(aid+'.json'),{'prompt':prompt,'response':d})
    if r.status_code==429 and not d.get('id') and not d.get('usage'):
        lane.settle(aid,0);reject(gate_path(out),cfg['model'],str(d.get('error',{}).get('message','')),r.headers.get('Retry-After'))
        append_jsonl(out/'judge_rejections.jsonl',{'attempt_id':aid,'task':task,'http_status':429,'actual_usd':0});raise RateLimitRejected('BYOK upstream429; retry via shared gate')
    if r.status_code!=200:
        if r.status_code in [400,401,402,403,404]:raise GatewayAccessError(r.status_code,'BYOK access rejected; private raw preserved')
        raise RuntimeError('BYOK inference failed; reservation preserved')
    identity=inline_identity(d)
    cost=accounted_cost(d.get('usage',{}),identity or {},cfg)
    lane.settle(aid,cost['conservative_total_usd'])
    try:verify_byok(d,identity or {})
    except ValueError as exc:raise GatewayAccessError(502,str(exc)) from exc
    evidence=profiles.reasoning_evidence(d)
    append_jsonl(out/'judge_metrics.jsonl',{'attempt_id':aid,'task':task,'latency_seconds':time.monotonic()-start,'rate_gate_wait_seconds':wait,'usage':d['usage'],'actual_usd':cost['upstream_reported_usd'],'ledger_usd':cost['conservative_total_usd'],'cost_accounting':cost,'reasoning_evidence':evidence,'judge_config_sha256':digest(cfg),'is_byok':True,'provider':'Cerebras'})
    if not evidence['verified']:raise GatewayAccessError(502,'BYOK reasoning evidence absent')
    if d['choices'][0]['finish_reason']!='stop':raise RuntimeError('Incomplete Judge output; no fabricated score')
    return d['choices'][0]['message']['content']
def score(label):
    source=DATA/'evaluations'/label;out=FAST/label;out.mkdir(exist_ok=True)
    for name in ['generation_requests.jsonl','generations.jsonl','samples.json']:
        target=out/name
        if not target.exists():os.link(source/name,target)
    m=read_json(source/'manifest.json');m.update(target=label+'-CerebrasBYOK',judge_protocol=PROFILE,judges_sha256=digest({'evaluation':CFG}),source_manifest_sha256=digest(read_json(source/'manifest.json')))
    write_json(out/'manifest.json',m)
    old_auth=common.eval_auth
    def lane_auth(directory):
        a=old_auth(directory);a['rate_state_path']=str(DATA/'shared/cerebras_byok_evaluation_rate.json');return a
    common.eval_auth=lane_auth
    profiles.frozen_judges=lambda *args,**kwargs:{**original_profiles,'evaluation':CFG}
    native.complete=complete;os.environ['HUMANLM_API_MIN_INTERVAL_SECONDS']='0.5'
    common.score(out)
def watch():
    processes={};targets=['Jfix0','Jfix175','Jfix225','Jfix276']
    while time.time()<read_json(C/'stage.json')['deadline_unix']:
        for label in targets:
            if label in processes:continue
            if not (DATA/'evaluations'/label/'generation_result.json').exists():continue
            log=(C/(label+'-cerebras-byok.log')).open('a');p=subprocess.Popen([sys.executable,__file__,'score',label],stdout=log,stderr=subprocess.STDOUT,start_new_session=True);processes[label]=p
        state={k:{'pid':p.pid,'returncode':p.poll(),'summary_exists':(FAST/k/'summary.json').exists()} for k,p in processes.items()};write_json(C/'cerebras-evaluation-state.json',{'unix_time':time.time(),'targets':targets,'processes':state,'new_generation_calls':0,'lane_cap_usd':25,'legacy_evaluation_unchanged':True})
        if len(processes)==len(targets) and all(p.poll() is not None for p in processes.values()):break
        time.sleep(20)
if __name__=='__main__':
    if sys.argv[1]=='watch':watch()
    else:score(sys.argv[2])