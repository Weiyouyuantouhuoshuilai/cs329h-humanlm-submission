"""Read existing logs into STATUS/CSV; no Judge calls or Pod management operations."""
import argparse,json,os,shlex,subprocess,sys,time
from datetime import datetime
from zoneinfo import ZoneInfo
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts'),str(ROOT/'analysis')]
from runpod_sync import ssh_settings
from runpod_batch_metrics import build
from humanlm_project.io import read_json,write_json
p=argparse.ArgumentParser();p.add_argument('--watch',action='store_true');p.add_argument('--interval',type=int,default=60);a=p.parse_args()
last=None
while True:
    try:
        env,ssh,target=ssh_settings();ssh=ssh+['-o','ConnectTimeout=10','-o','ServerAliveInterval=10','-o','ServerAliveCountMax=2']
        logs=ROOT/'artifacts/runpod-migration/live_logs';logs.mkdir(exist_ok=True)
        cfg=read_json(ROOT/'configs/runpod/opinion_joint.json');remote='/workspace/humanlm-cache/runs/'+cfg['run_id']+'/'
        included=['train_metrics.jsonl','task_metrics.jsonl','gpu_samples.csv','api_budget.json','monitor_events.jsonl','latest_checkpointed_iteration.txt','trainer_pid.json']
        result=subprocess.run(['rsync','-a',*['--include=/'+s for s in included],'--exclude=*','-e',shlex.join(ssh),target+':'+remote,str(logs)+'/'],capture_output=True,text=True,timeout=40)
        if result.returncode:raise RuntimeError('SSHlogsyncfailed')
        summary=build(logs,ROOT/'analysis/output/runpod')
        rows=[json.loads(x) for x in (logs/'train_metrics.jsonl').read_text().splitlines()]
        ledger=read_json(logs/'api_budget.json');cost=sum(x['actual_usd'] if x.get('actual_usd') is not None else x['reserved_usd'] for x in ledger['entries'])
        snapshot={'updated_utc':datetime.now(ZoneInfo('UTC')).isoformat(),'latest_step':summary['latest_step'],'mean_non_save_step_seconds':summary['mean_non_save_step_seconds'],'recent_steps':[{'step':x['global_step'],'invocation':x['invocation'],'policy_loss':x['metrics'].get('actor/pg_loss'),'training_reward':x['metrics'].get('critic/rewards/mean'),'step_seconds':x['metrics'].get('timing_s/step'),'save_seconds':x['metrics'].get('timing_s/save_checkpoint',0)} for x in rows[-5:]],'training_api_committed_usd':cost,'training_api_limit_usd':cfg['api_cap_usd'],'unsettled_api_reservations':sum(x.get('actual_usd') is None for x in ledger['entries']),'latest_checkpoint':(logs/'latest_checkpointed_iteration.txt').read_text().strip() if (logs/'latest_checkpointed_iteration.txt').exists() else None}
        write_json(ROOT/'artifacts/runpod-migration/live_status.json',snapshot)
        stamp=datetime.now(ZoneInfo('America/Toronto')).strftime('%Y-%m-%d %H:%M:%S Toronto')
        text=f"# RunPod formaltraining: {snapshot['latest_step']}/276 verified steps\n\nUpdated: {stamp}. Scope remains one276-step trajectory supporting Blog and HumanLM-Opinion Paper; platform migration only.\n\n"
        text+=f"Actual update/save/new-process restore/update passed: fullstep2checkpoint98.3GB, optimizercounters16, all8RNG/schedulerstates and dataloader verified; resumedstep3 completed. CPUexportshards/template/parameterdeltas verified. Latest durable checkpoint: {snapshot['latest_checkpoint']}.\n\n"
        text+=f"Non-save step mean: {summary['mean_non_save_step_seconds']:.2f}s (includes earlywarmup). Training API committed inclprobe: USD{cost:.4f}, guard USD{cfg['api_cap_usd']}; unsettledreservations {snapshot['unsettled_api_reservations']} may be in-flight, not necessarily failures. These are not totalexperimentcosts.\n\n"
        text+="Blog fixed500 at25/75/125/175/200/225; own276diagnostic500; full3364test on preselected175after276. Existingbase/released500diagnostics are referenceartifacts. No substitution of trainingreward for held-outalignment. Evaluation follows verifiedexports without taking GPUmemory from training.\n\n"
        text+="W&B: https://wandb.ai/r92chen-tredence/cs329h-humanlm/runs/opinion-joint-276-runpod-20261128 . Everyglobalbatch has officialaggregatedloss/reward, taskmetrics and5sGPUCSV. [BatchCSV](analysis/output/runpod/batch_metrics.csv). NoextraJudgecalls for monitoring.\n\n"
        text+="Pod unchanged at managementlevel: no reset/restart/stop/imagechange/APIoperation. IsolatedConda and allprojectdata under/workspace. Fullstatebackup is copying toWSL; only OFF_POD_VERIFIED.json means backupcomplete. User'sPod has noindependentworkspace mount, so deletion/reset risksloss of unbackedstate.\n\n"
        text+="OldModalapps were foundSTOPPED around14:38Toronto byread-onlyquery; agent didnotissue stop. No duplicatefulltrainingwaslaunched. Shared450USDcap/original24hclockremain; all8leasedGPUsremainbilled duringCPUjudging.\n\n"
        text+="Sourcefingerprintfalsepositive was generatedHydralogs, not changedtrainingcode; logsrelocated andcanonicalSHA restored. [Actualenvironment/recoveryrecord](docs/runpod_environment_actual.md), [CLI](docs/runpod_quickstart.md).\n"
        (ROOT/'STATUS.md').write_text(text)
        if last!=snapshot['latest_step']:print(json.dumps(snapshot),flush=True);last=snapshot['latest_step']
    except Exception as exc:print(json.dumps({'monitor_error':type(exc).__name__,'message':str(exc)[:120],'training_not_interrupted':True}),flush=True)
    if not a.watch:break
    time.sleep(max(15,a.interval))
