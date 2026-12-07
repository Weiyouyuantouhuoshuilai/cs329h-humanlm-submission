"""B500 phased entry. Default plan is local and free; no spend without new approval."""
import argparse,json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT)]
from humanlm_project.io import digest,read_json,write_json
from humanlm_project.research_b_endpoint import validate_spec

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['plan','start','advance','result'])
    p.add_argument('--authorization',default=str(ROOT/'research/proposals/B500-statev1.json'))
    p.add_argument('--execute',action='store_true');a=p.parse_args();spec=read_json(a.authorization)
    validate_spec(spec,execution=False);receipt=ROOT/'artifacts/B500-statev1-run.json'
    if a.command=='plan' or (a.command in ('start','advance') and not a.execute):
        print(json.dumps({'execute':False,'proposal':spec,'next':'new budget/deadline approval required'},ensure_ascii=False,indent=2));return
    if a.command in ('start','advance'):validate_spec(spec)
    if a.command=='start' and receipt.exists():raise FileExistsError('Existing B submission: inspect/advance original call, never blind resubmit')
    from humanlm_project.credentials import load_project_env
    values=load_project_env(ROOT,required=('MODAL_TOKEN_ID','MODAL_TOKEN_SECRET','OPENROUTER_API_KEY') if a.command!='result' else ('MODAL_TOKEN_ID','MODAL_TOKEN_SECRET'))
    import modal
    record=read_json(receipt) if receipt.exists() else {'phase':'new','spec_sha256':digest(spec)}
    if record['spec_sha256']!=digest(spec):raise ValueError('B stage specification changed')
    if a.command!='start':
        if not record.get('call_id'):raise RuntimeError('Submission uncertain: reconcile Modal before any retry')
        try:result=modal.FunctionCall.from_id(record['call_id']).get(timeout=0)
        except TimeoutError:print(json.dumps({'phase':record['phase'],'state':'pending','call_id':record['call_id']}));return
        if record['phase']=='scoring':
            write_json(ROOT/'artifacts/B500-statev1-summary.json',result);record['phase']='completed';write_json(receipt,record)
            print(json.dumps(result,ensure_ascii=False,indent=2));return
        if record['phase']=='completed':print(json.dumps({'state':'completed','summary':'artifacts/B500-statev1-summary.json'}));return
        if a.command=='result':print(json.dumps({'phase':record['phase'],'state':'phase_completed','next':'advance --execute to submit the next authorized phase'}));return
        if record['phase']=='preparing':record['prepared']=result
    from infra.b_endpoint_modal import BEndpointBackend
    record['submission_from_phase']=record['phase'];record['call_id']=None;write_json(receipt,record)
    backend=BEndpointBackend(ROOT,values);backend.start()
    try:
        if a.command=='start':call=backend.prepare.spawn(spec);record['phase']='preparing'
        elif record['phase']=='preparing':
            prepared=record['prepared'];call=backend.generate.spawn(prepared['manifests']['B'],prepared['identities']['B']['manifest_sha256']);record['phase']='generating'
        elif record['phase']=='generating':call=backend.score.spawn(spec);record['phase']='scoring'
        else:raise RuntimeError('Unexpected B phase; preserve receipt')
        record['call_id']=call.object_id;write_json(receipt,record)
        print(json.dumps({'phase':record['phase'],'call_id':call.object_id,'new_training_steps':0}))
    finally:backend.close()
if __name__=='__main__':main()
