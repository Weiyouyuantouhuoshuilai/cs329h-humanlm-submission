"""Default is free plan display. Only a matching new CPU-stage authorization permits submission."""
import argparse,json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT)]
from humanlm_project.io import read_json,write_json
from humanlm_project.judge_profile import profile_identity

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['plan','start','result'])
    p.add_argument('--authorization',default=str(ROOT/'research/proposals/a-reuse-optional-CPU.json'));p.add_argument('--execute',action='store_true');a=p.parse_args()
    spec=read_json(a.authorization);receipt=ROOT/'artifacts/a-reuse-run.json'
    if a.command=='plan' or (a.command=='start' and not a.execute):print(json.dumps(spec,ensure_ascii=False,indent=2));return
    if a.command=='start':
        if spec.get('approved') is not True or spec.get('scope')!='A-cache-only' or spec.get('judges_sha256')!=profile_identity() or not isinstance(spec.get('deadline_unix'),(int,float)) or time.time()+660>spec['deadline_unix'] or spec.get('cap_usd',0)<1:
            raise PermissionError('New approved CPU-only cap and deadline required; no cloud call made')
        if receipt.exists():raise FileExistsError('Existing submission: inspect its call ID instead of resubmitting')
    from humanlm_project.credentials import load_project_env
    load_project_env(ROOT,required=('MODAL_TOKEN_ID','MODAL_TOKEN_SECRET'))
    import modal
    if a.command=='start':
        from infra.a_reuse_modal import AReuseBackend
        # Record submission uncertainty before spawning: never blind retry a paid submission.
        write_json(receipt,{'state':'submitting','judge_sha256':profile_identity(),'call_id':None})
        backend=AReuseBackend(ROOT);backend.start()
        try:
            call=backend.verify.spawn(spec);write_json(receipt,{'state':'submitted','judge_sha256':profile_identity(),'call_id':call.object_id})
            print(json.dumps({'state':'submitted','call_id':call.object_id}))
        finally:backend.close()
    else:
        recorded=read_json(receipt)
        if not recorded.get('call_id'):raise RuntimeError('Submission uncertain: reconcile Modal before retry')
        try:result=modal.FunctionCall.from_id(recorded['call_id']).get(timeout=0)
        except TimeoutError:print(json.dumps({'state':'pending','call_id':recorded['call_id']}));return
        write_json(ROOT/'artifacts/A-reuse-summary.json',result)
        print(json.dumps(result,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
