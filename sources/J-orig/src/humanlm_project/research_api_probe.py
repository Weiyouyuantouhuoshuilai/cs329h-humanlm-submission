"""One bounded CPU Judge access call for the identical frozen roles, only after explicit paid authorization."""
import json,os,sys,time
from pathlib import Path
from .io import read_json,write_json,digest
from .research_execution import pod_only,authorize,reserve_stage_fixed_costs

def probe(project,auth,output):
    project=pod_only(project)
    from .judge_profile import frozen_judges
    cfg=frozen_judges(project)
    authorize(auth,action='probe-judges',identity=digest(cfg));reserve_stage_fixed_costs(auth)
    from .credentials import load_project_env
    load_project_env(project,required=('OPENROUTER_API_KEY',))
    out=Path(output).resolve()
    if not out.is_relative_to('/workspace'):raise ValueError('Probe evidence stays on Pod')
    if out.exists():raise FileExistsError('Do not silently repeat a billed probe')
    out.mkdir(parents=True)
    os.environ.update(HUMANLM_RUN_DIR=str(out),HUMANLM_API_LEDGER=str(auth['ledger_path']),HUMANLM_GLOBAL_API_CAP=str(auth['total_cap_usd']),
      HUMANLM_GLOBAL_API_MAX_REQUESTS=str(auth['max_api_requests']),HUMANLM_API_RATE_STATE=auth['rate_state_path'],
      HUMANLM_EVALUATION_DEADLINE_UNIX=str(auth['deadline_unix']),HUMANLM_OFFICIAL_UTILS=str(project/'external/humanlm/humanlm/utils.py'))
    from .training_reward import group_prompt,complete as training_complete
    from .protocol import STATE_CONFIG
    from .official_judge import group
    sys.path.insert(0,str(project/'evaluation'))
    evaluation_complete=training_complete
    prompt=group_prompt(['Brief, direct language.'],'A short direct answer.',{'raw_prompt':json.dumps([{'role':'user','name':'HUMAN','content':'A short discussion.'}]),'state_name':'communication','state_desc':STATE_CONFIG['communication']['desc']})
    results={}
    for name,client in [('training',training_complete)]:
        if time.time()>=auth['deadline_unix']:raise RuntimeError('Probe stage expired')
        started=time.monotonic();raw=client(prompt,cfg[name],'cpu_access_probe');group(raw,1)
        results[name]={'latency_seconds':time.monotonic()-started,'canonical_model':cfg[name]['canonical_model'],'native_parse':'passed'}
    results['evaluation']={**results['training'],'origin':'same_frozen_model_payload_access_probe_reused'}
    receipt={'passed':True,'stage_id':auth['stage_id'],'judge_config_sha256':digest(cfg),'results':results,
             'scope':'one actual access/parse call shared by identical training/evaluation profiles; not four-candidate or throughput validation'}
    write_json(out/'probe_receipt.json',receipt);return receipt
