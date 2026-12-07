"""Local controller; transfers code/secrets and reads only aggregate metadata."""
import argparse,json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from humanlm_project.io import read_json,write_json,digest

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['start','status','result','cancel']);p.add_argument('--execute',action='store_true');a=p.parse_args()
    auth=read_json(ROOT/'research/stages/rq1-public-qh-20261130.authorized.json');receipt=ROOT/'artifacts/rq1-endpoint-modal-run.json'
    if a.command=='start' and not a.execute:
        print(json.dumps({'execute':False,'authorized_usd':100,'initial_samples':100,'maximum_samples':500,'scope_sha256':digest(auth)}));return
    if a.command=='start' and (receipt.exists() or not auth.get('approved') or time.time()>=auth['deadline_unix']):raise RuntimeError('Existing call or unapproved/expired stage; no blind resubmit')
    from humanlm_project.credentials import load_project_env
    required=('MODAL_TOKEN_ID','MODAL_TOKEN_SECRET','HF_TOKEN','ANTHROPIC_API_KEY') if a.command=='start' else ('MODAL_TOKEN_ID','MODAL_TOKEN_SECRET')
    env=load_project_env(ROOT,required=required)
    import modal
    volume=modal.Volume.from_name(auth['volume'],create_if_missing=False,version=2)
    def metadata(name):
        # The Volume HTTP reader can observe an empty/old inode while the
        # coordinator atomically publishes a live JSON ledger. Retry snapshots;
        # this reader never writes or resets the remote ledger.
        for attempt in range(4):
            try:
                data=b''.join(volume.read_file('/research/'+auth['stage_id']+'/'+name))
                if len(data)>4*1024**2:raise ValueError('Metadata size limit; never fetch raw payloads')
                return json.loads(data.decode("utf-8"))
            except (modal.exception.NotFoundError,json.JSONDecodeError,UnicodeDecodeError):
                if attempt<3:time.sleep(.25)
        return None
    if a.command=='start':
        from infra.research_endpoint_modal import EndpointBackend
        backend=EndpointBackend(ROOT,env);backend.start()
        try:
            # Persist uncertainty before spawn; a disconnected submission must be reconciled.
            write_json(receipt,{'state':'submission_inflight','call_id':None,'spec_sha256':digest(auth)})
            call=backend.run_fn.spawn(auth)
            write_json(receipt,{'state':'submitted','call_id':call.object_id,'spec_sha256':digest(auth),'authorized_usd':100,'initial_panel_size':100,'submitted_unix':time.time()})
            print(json.dumps(read_json(receipt)))
        finally:backend.close()
        return
    if a.command=='status':
        output={'receipt':read_json(receipt) if receipt.exists() else None,'status':metadata('status.json')}
        ledger=metadata('stage_budget.json')
        if ledger:
            entries=ledger['entries'];output['budget']={'reserved_or_actual_usd':sum(e['actual_usd'] if e.get('actual_usd') is not None else e['reserved_usd'] for e in entries),'settled_api_usd':sum(e['actual_usd'] for e in entries if e['kind']=='judge_direct' and e.get('actual_usd') is not None),'api_attempts':sum(e['kind']=='judge_direct' for e in entries)}
        if ledger is None:output['budget_snapshot_pending']=True
        print(json.dumps(output,ensure_ascii=False,indent=2));return
    record=read_json(receipt)
    if not record.get('call_id'):raise RuntimeError('Uncertain submission; inspect Modal before retry/cancel')
    if a.command=='cancel':
        if not a.execute:print(json.dumps({'execute':False,'action':'cancel coordinator and recorded GPU children'}));return
        for name in ('Q','H'):
            gpu=metadata('v100/'+name+'/gpu_call.json')
            if gpu and gpu.get('call_id'):modal.FunctionCall.from_id(gpu['call_id']).cancel(terminate_containers=True)
        modal.FunctionCall.from_id(record['call_id']).cancel(terminate_containers=True)
        record['state']='cancelled';write_json(receipt,record);print(json.dumps(record));return
    try:result=modal.FunctionCall.from_id(record['call_id']).get(timeout=0)
    except TimeoutError:print(json.dumps({'state':'pending','call_id':record['call_id']}));return
    enriched=metadata('v100/endpoint_summary.json')
    if enriched and enriched.get('analysis_revision')=='rq1-endpoint-dimension-diagnostics-v1':result=enriched
    write_json(ROOT/'artifacts/rq1-public-qh-v100-summary.json',result)
    record['state']='completed';write_json(receipt,record)
    print(json.dumps(result,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
