"""Continue the authorized Q/H100 stage to fixed500; metadata-only local controller."""
import argparse,json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from humanlm_project.io import read_json,write_json,digest

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['start','status','result','cancel']);p.add_argument('--execute',action='store_true');a=p.parse_args()
    spec=read_json(ROOT/'research/stages/rq1-public-qh-20261130.authorized.json');extension=read_json(ROOT/'research/stages/rq1-public-qh-20261130.extend500.authorized.json');path=ROOT/'artifacts/rq1-endpoint-modal-extend500-run.json'
    if a.command=='start' and not a.execute:
        print(json.dumps({'execute':False,'total_cumulative_cap_usd':100,'reuse_first100':True,'gpu_concurrency':2,'extension_sha256':digest(extension)}));return
    if a.command=='start' and (path.exists() or extension.get('approved') is not True or time.time()>=extension['deadline_unix']):raise RuntimeError('Existing/uncertain call or unapproved/expired extension; inspect before resubmission')
    from humanlm_project.credentials import load_project_env
    values=load_project_env(ROOT,required=('MODAL_TOKEN_ID','MODAL_TOKEN_SECRET','HF_TOKEN','ANTHROPIC_API_KEY') if a.command=='start' else ('MODAL_TOKEN_ID','MODAL_TOKEN_SECRET'))
    import modal
    volume=modal.Volume.from_name(spec['volume'],create_if_missing=False,version=2);prefix='/research/'+spec['stage_id']+'/'
    def metadata(name):
        for attempt in range(4):
            try:
                raw=b''.join(volume.read_file(prefix+name))
                if len(raw)>4*1024**2:raise ValueError('Small metadata only; no local payloads')
                return json.loads(raw)
            except (FileNotFoundError,modal.exception.NotFoundError,json.JSONDecodeError,UnicodeDecodeError):
                if attempt<3:time.sleep(.25)
        return None
    if a.command=='start':
        from infra.research_endpoint_modal import EndpointBackend
        backend=EndpointBackend(ROOT,values,generation_concurrency=2);backend.start()
        try:
            write_json(path,{'state':'submission_inflight','call_id':None,'extension_sha256':digest(extension)})
            call=backend.extend_fn.spawn(spec,extension)
            record={'state':'submitted','call_id':call.object_id,'extension_sha256':digest(extension),'cumulative_cap_usd':100,'submitted_unix':time.time()};write_json(path,record);print(json.dumps(record),flush=True)
        finally:backend.close()
        return
    record=read_json(path)
    if a.command=='status':
        out={'receipt':record,'status':metadata('extension500_status.json'),'models':{name:{'progress':metadata('v500/'+name+'/generation_progress.json'),'gpu_call':metadata('v500/'+name+'/gpu_call.json'),'result':metadata('v500/'+name+'/gpu_result.json')} for name in ('Q','H')}}
        ledger=metadata('stage_budget.json')
        if ledger:
            rows=ledger['entries'];out['budget']={'committed_including_reservations':sum(x['actual_usd'] if x.get('actual_usd') is not None else x['reserved_usd'] for x in rows),'api_actual_usd':sum(x.get('actual_usd') or 0 for x in rows if x['kind']=='judge_direct'),'api_attempts':sum(x['kind']=='judge_direct' for x in rows)}
        if ledger is None:
            out['budget_snapshot_pending']=True
            observed=ROOT/'artifacts/rq1-remote-api-progress.json'
            if observed.exists():
                last=read_json(observed)
                out['last_cpu_verified_api_cost']={'observed_unix':last['observed_unix'],'api_actual_usd':last['api_actual_usd'],'paid_calls':last['paid_calls'],'note':'Settled API cost only; full ledger reservations remain controlled by remote scorer'}
        write_json(ROOT/'artifacts/rq1-endpoint-extend500-progress.json',out);print(json.dumps(out,ensure_ascii=False,indent=2));return
    if not record.get('call_id'):raise RuntimeError('Uncertain submission; inspect before retry or cancellation')
    if a.command=='cancel':
        if not a.execute:print(json.dumps({'execute':False,'action':'cancel extension and its recorded GPU children'}));return
        for name in ('Q','H'):
            gpu=metadata('v500/'+name+'/gpu_call.json')
            if gpu and gpu.get('call_id'):modal.FunctionCall.from_id(gpu['call_id']).cancel(terminate_containers=True)
        modal.FunctionCall.from_id(record['call_id']).cancel(terminate_containers=True);record['state']='cancelled';write_json(path,record);print(json.dumps(record));return
    try:result=modal.FunctionCall.from_id(record['call_id']).get(timeout=0)
    except TimeoutError:print(json.dumps({'state':'pending','call_id':record['call_id']}));return
    write_json(ROOT/'artifacts/rq1-public-qh-v500-summary.json',result);record['state']='completed';write_json(path,record);print(json.dumps(result,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
