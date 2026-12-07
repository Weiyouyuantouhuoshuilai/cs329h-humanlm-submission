"""Watch an existing paid stage; no training/decoding/Judge submissions."""
import json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from humanlm_project.io import read_json,write_json
from humanlm_project.credentials import load_project_env

def main():
    spec=read_json(ROOT/'research/stages/rq1-public-qh-20261130.authorized.json')
    receipt=read_json(ROOT/'artifacts/rq1-endpoint-modal-run.json')
    if not spec.get('approved') or spec['budget_proposal_usd']['total']!=100 or not receipt.get('call_id'):raise PermissionError('Existing authorized coordinator required')
    env=load_project_env(ROOT,required=('MODAL_TOKEN_ID','MODAL_TOKEN_SECRET','HF_TOKEN','ANTHROPIC_API_KEY'))
    import modal
    from infra.research_endpoint_modal import EndpointBackend
    backend=EndpointBackend(ROOT,env);backend.start();coordinator=modal.FunctionCall.from_id(receipt['call_id'])
    try:
        while time.time()<spec['deadline_unix']:
            try:result=coordinator.get(timeout=0)
            except modal.exception.FunctionTimeoutError:raise RuntimeError('Coordinator timed out; no automatic replay')
            except TimeoutError:result=None
            if result is not None:
                print(json.dumps({'phase':'scoring_completed','budget':result['budget']}),flush=True)
                analysis=backend.analyze_fn.spawn(spec)
                write_json(ROOT/'artifacts/rq1-endpoint-modal-analysis-call.json',{'call_id':analysis.object_id,'state':'submitted'})
                print(json.dumps({'phase':'paired_analysis','call_id':analysis.object_id}),flush=True)
                while time.time()<spec['deadline_unix']:
                    try:result=analysis.get(timeout=30);break
                    except modal.exception.FunctionTimeoutError:raise RuntimeError('Analysis function timed out; preserve existing result')
                    except TimeoutError:print(json.dumps({'phase':'paired_analysis_pending'}),flush=True)
                else:raise RuntimeError('Stage deadline during analysis')
                write_json(ROOT/'artifacts/rq1-public-qh-v100-summary.json',result)
                receipt['state']='completed';write_json(ROOT/'artifacts/rq1-endpoint-modal-run.json',receipt)
                print(json.dumps({'phase':'completed','budget':result['budget'],'core':{k:result['metrics'][k] for k in ('R','S_mean','D_mean')}}),flush=True);return
            progress=backend.progress_fn.remote(spec)
            write_json(ROOT/'artifacts/rq1-endpoint-progress-summary.json',progress)
            print(json.dumps({'phase':'scoring','accepted_jobs':progress['accepted_logical_jobs'],'nominal_jobs':progress['nominal_jobs'],'settled_api_usd':progress['settled_api_usd'],'api_attempts':progress['api_attempts'],'score_errors':progress['score_errors'],'remaining_minutes_at_average_rate':round(progress['estimated_remaining_score_minutes'],1)}),flush=True)
            time.sleep(45)
        raise RuntimeError('Stage deadline; preserve evidence and inspect coordinator')
    finally:backend.close()
if __name__=='__main__':main()
