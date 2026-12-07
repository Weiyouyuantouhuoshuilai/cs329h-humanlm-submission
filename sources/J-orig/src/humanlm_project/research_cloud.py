"""Direct Pod↔Modal orchestration with durable submission uncertainty handling."""
import fcntl,hashlib,json,time
from pathlib import Path
from .io import read_json,write_json,read_jsonl,digest
from .research_execution import authorize,authorize_evaluation,reserve_once,pod_only
from .research_evaluation import offload_plan
from .budget import Ledger

def verify_model_export(path,receipt):
    path=Path(path).resolve()
    if receipt.get('status')!='passed' or not receipt.get('files'):raise ValueError('Verified immutable export receipt required')
    actual={str(p.relative_to(path)) for p in path.rglob('*') if p.is_file()}
    if actual!=set(receipt['files']) or any(Path(n).name.startswith('.env') for n in actual):raise ValueError('Export contains unverified or secret files')
    for name,entry in receipt['files'].items():
        p=path/name
        if not p.resolve().is_relative_to(path) or p.is_symlink() or not p.is_file() or p.stat().st_size!=entry['bytes']:raise ValueError('Export file missing/unsafe')
        with p.open('rb') as stream:h=hashlib.file_digest(stream,'sha256').hexdigest()
        if h!=entry['sha256']:raise ValueError('Model export checksum mismatch')

def submit(directory,auth,backend,*,model_receipt):
    directory=Path(directory);m=read_json(directory/'manifest.json')
    authorize_evaluation(auth,m)
    if model_receipt.get('model_identity')!=m['model_identity']:raise ValueError('Export/model identity mismatch')
    if m['deadline_unix']>auth['deadline_unix']:raise ValueError('Manifest exceeds stage deadline')
    from .research_execution import reserve_stage_fixed_costs
    reserve_stage_fixed_costs(auth)
    verify_model_export(m['model']['path'],model_receipt)
    requests=read_jsonl(directory/'generation_requests.jsonl')
    if digest(requests)!=m['requests_sha256']:raise ValueError('Request transfer checksum mismatch')
    prefix='/research/'+digest(m)
    plan=offload_plan(m,pod_output=str(directory),modal_prefix=prefix)
    plan['model_files_sha256']=digest(model_receipt.get('files',{}));plan['model_identity']=m['model_identity']
    with (directory/'modal.writer.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        receipt_path=directory/'modal_call.json'
        attempt=1
        if receipt_path.exists():
            previous=read_json(receipt_path)
            attempt=previous.get('prepare_attempt',1)+1
            if previous['manifest_sha256']!=digest(m):raise ValueError('Cross-manifest call receipt')
            if previous.get('call_id'):return previous
            if previous.get('state')!='preparing':raise RuntimeError('Uncertain previous submission; reconcile with Modal before spawning again')
        if attempt>auth.get('max_prepare_attempts',3):raise RuntimeError('Bounded Modal prepare retries exhausted')
        ledger=Ledger(auth['ledger_path'],limit=auth['total_cap_usd'],reserve=0,strict_limit=True)
        amount=float(auth['evaluation_compute_ceiling_by_target'][m['target']])
        reserve_once(ledger,'modal/'+digest(m),amount,'modal_compute_upper')
        receipt={'manifest_sha256':digest(m),'state':'preparing','prefix':prefix,'reserved_usd':amount,'call_id':None,'prepare_attempt':attempt}
        write_json(receipt_path,receipt)
        backend.start()
        try:
            probe=backend.probe()
            if not probe.get('passed') or probe.get('gpu_count')!=0 or probe.get('parser_sha256')!=m['protocol']['native_parser_sha256']:raise ValueError('Modal CPU compatibility/source probe failed')
            backend.upload(plan)
            receipt['state']='submission_inflight';write_json(receipt_path,receipt)
            call_id=backend.spawn('/workspace/humanlm-cache'+prefix+'/manifest.json',digest(m))
            receipt.update(state='submitted',call_id=call_id);write_json(receipt_path,receipt)
        finally:backend.close()
        return receipt

def collect(directory,backend):
    directory=Path(directory);m=read_json(directory/'manifest.json');receipt=read_json(directory/'modal_call.json')
    if receipt['manifest_sha256']!=digest(m) or not receipt.get('call_id'):raise ValueError('No matching durable call ID')
    cached=receipt.get('state')=='collected' and (directory/'generations.jsonl').exists()
    if cached:result=receipt['result']
    else:
        try:result=backend.get(receipt['call_id'],timeout=0)
        except TimeoutError:return {'state':'pending','call_id':receipt['call_id']}
    for name in ('generations.jsonl','generation_result.json','no_repeat_runtime.jsonl','gpu_samples.csv'):
        if cached:continue
        try:data=backend.read(receipt['prefix']+'/'+name)
        except FileNotFoundError:continue
        temp=directory/(name+'.transfer');temp.write_bytes(data);temp.replace(directory/name)
    rows=read_jsonl(directory/'generations.jsonl');req={q['cache_key']:q for q in read_jsonl(directory/'generation_requests.jsonl')}
    if len(rows)!=m['request_count'] or len({g['cache_key'] for g in rows})!=len(rows):raise ValueError('Incomplete or duplicate generation result')
    for row in rows:
        q=req[row['cache_key']]
        if any(row.get(k)!=v for k,v in q.items()):raise ValueError('Returned request identity mismatch')
        if row.get('status')=='generated' and hashlib.sha256(row['raw_generation'].encode()).hexdigest()!=row['generation_sha256']:raise ValueError('Generation transport corruption')
    receipt['state']='collected';receipt['result']=result;write_json(directory/'modal_call.json',receipt)
    return receipt

def production_backend(project,auth,manifest,*,read_only=False):
    """Guard before even constructing an SDK app or consulting credentials."""
    pod_only(project);authorize_evaluation(auth,manifest,read_only=read_only)
    from .credentials import load_project_env
    load_project_env(project,required=('MODAL_TOKEN_ID','MODAL_TOKEN_SECRET'))
    import sys
    if str(project) not in sys.path:sys.path.insert(0,str(project))
    from infra.research_modal_backend import ModalBackend
    return ModalBackend(project,auth['modal_volume_name'])
