#!/usr/bin/env python3
"""WSL-side explicit SSH upload and resumable off-Pod recovery transfer."""
import argparse,hashlib,json,os,shlex,subprocess,sys,tarfile,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from humanlm_project.io import read_json,write_json
from humanlm_project.runpod_runtime import settings,source_identity

def bundle(destination):
    cfg,_,_=settings()
    required=[ROOT/cfg['runtime_overlay']/"verl",ROOT/"data/training"/cfg['dataset_candidate']/"train.parquet",ROOT/"data/training"/cfg['dataset_candidate']/cfg['validation_filename'],ROOT/"data/validation_panel_500.json"]
    missing=[str(p.relative_to(ROOT)) for p in required if not p.exists()]
    if missing:raise RuntimeError('Legacy deployment bundle requires generated remote assets; a source-only checkout is not self-contained: '+', '.join(missing)+'. See docs/NEW_POD_READINESS.md')
    destination=Path(destination).resolve();destination.parent.mkdir(parents=True,exist_ok=True)
    roots=['src','scripts','infra','configs','evaluation','external/humanlm','pyproject.toml','uv.lock','README.md','docs/runpod_quickstart.md',cfg['runtime_overlay'],'data/training/'+cfg['dataset_candidate'],'data/validation_panel_500.json',cfg['preflight_dir']+'/evaluation_transport.json',cfg['preflight_dir']+'/execution_clock.json','artifacts/runpod-migration/reused_evidence.json','artifacts/runpod-migration/training_api_seed']
    def allowed(info):
        path=Path(info.name)
        if any(n in {'.git','.venv','__pycache__','.pytest_cache'} or n.startswith('.env') for n in path.parts):return None
        if info.issym() or info.islnk():raise RuntimeError('Symlink in deploy sources: '+info.name)
        return info
    temporary=destination.with_name(destination.name+'.partial')
    with tarfile.open(temporary,'w:gz') as archive:
        for relative in roots:
            source=ROOT/relative
            if source.exists():archive.add(source,arcname='cs329h-runpod/'+relative,filter=allowed)
    temporary.replace(destination)
    with destination.open('rb') as stream:checksum=hashlib.file_digest(stream,'sha256').hexdigest()
    write_json(destination.with_suffix(destination.suffix+'.json'),{'sha256':checksum,'bytes':destination.stat().st_size,'source_identity':source_identity(),'credentials_included':False})
    return {'bundle':str(destination),'bytes':destination.stat().st_size,'sha256':checksum,'credentials_included':False}

def ssh_settings():
    from humanlm_project.credentials import project_environment
    env=project_environment(ROOT,required=('RUNPOD_SSH_HOST','RUNPOD_SSH_PORT','RUNPOD_SSH_KEY_PATH'))
    host=env['RUNPOD_SSH_HOST'];user=env.get('RUNPOD_SSH_USER','root');port=int(env['RUNPOD_SSH_PORT']);key=Path(env['RUNPOD_SSH_KEY_PATH']).expanduser()
    if not key.is_file() or not 0<port<65536 or host.startswith('-') or user.startswith('-') or any(c.isspace() for c in host+user):raise ValueError('Invalid SSH connection settings')
    return env,['ssh','-i',str(key),'-p',str(port),'-o','BatchMode=yes','-o','StrictHostKeyChecking=accept-new'],user+'@'+host

def remote(ssh,target,args,**kw):return subprocess.run([*ssh,target,shlex.join(args)],check=True,**kw)

def main():
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='action',required=True)
    b=sub.add_parser('bundle');b.add_argument('--output',default='artifacts/runpod-migration/deploy.tar.gz')
    sub.add_parser('upload');b=sub.add_parser('pull-backup');b.add_argument('--step',type=int,required=True)
    b=sub.add_parser('push-backup');b.add_argument('snapshot')
    a=p.parse_args()
    if a.action=="pull-backup":raise RuntimeError("Local checkpoint downloads are disabled by user policy. Use verified Pod-to-cloud or Pod-to-Pod transfer; see docs/NEW_POD_READINESS.md")
    if a.action=='bundle':print(json.dumps(bundle(a.output),indent=2));return
    env,ssh,target=ssh_settings();cfg,_,_=settings();run=cfg['run_id']
    # DirectTCP SSH is required; the basic RunPod SSH proxy does not support rsync/SCP.
    shell=shlex.join(ssh)
    if a.action=='upload':
        package=ROOT/'artifacts/runpod-migration/deploy.tar.gz';bundle(package)
        remote(ssh,target,['mkdir','-p','/workspace'])
        subprocess.run(['rsync','-a','--partial','-e',shell,str(package),target+':/workspace/humanlm-deploy.tar.gz'],check=True)
        remote(ssh,target,['tar','-xzf','/workspace/humanlm-deploy.tar.gz','-C','/workspace'])
        # Deploy only necessary runtime values; no Modal/RunPod tokens or privateSSHkeys.
        allowed=['OPENROUTER_API_KEY','ANTHROPIC_API_KEY','HF_TOKEN','WANDB_API_KEY','WANDB_ENTITY','WANDB_PROJECT','WANDB_BASE_URL','WANDB_CONSOLE']
        from humanlm_project.credentials import project_environment
        credentials=project_environment(ROOT,required=('OPENROUTER_API_KEY','ANTHROPIC_API_KEY','WANDB_API_KEY'))
        with tempfile.TemporaryDirectory() as folder:
            secret=Path(folder)/'.env';secret.write_text(''.join(k+'='+json.dumps(credentials[k])+'\n' for k in allowed if credentials.get(k)));secret.chmod(0o600)
            # .env is transferred separately over SSH, excluded from all deploy archives/logs.
            port=ssh[ssh.index('-p')+1]
            subprocess.run(['scp','-q','-i',ssh[2],'-P',port,'-o','StrictHostKeyChecking=accept-new',str(secret),target+':/workspace/cs329h-runpod/.env'],check=True)
        remote(ssh,target,['chmod','600','/workspace/cs329h-runpod/.env'])
        print('Uploaded sources/data and filtered.env. Bootstrap/training not started.')
    elif a.action=='pull-backup':
        if not 0<a.step<=276:raise ValueError('Invalid recovery step')
        remote_dir=f'/workspace/humanlm-cache/recovery/{run}-step{a.step}'
        remote(ssh,target,['python3','/workspace/cs329h-runpod/scripts/runpod.py','seal','--step',str(a.step),'--destination',remote_dir])
        base=Path(env.get('RUNPOD_BACKUP_DIR','/home/ruich/workspace/backups/cs329h-runpod')).expanduser();dest=base/f'{run}-step{a.step}';dest.mkdir(parents=True,exist_ok=True)
        subprocess.run(['rsync','-a','--partial','--info=progress2','-e',shell,target+':'+remote_dir+'/',str(dest)+'/'],check=True)
        from humanlm_project.runpod_recovery import verify
        result=verify(dest,cfg,source_identity()['sha256']);write_json(dest/'OFF_POD_VERIFIED.json',result)
        print(json.dumps(result,indent=2))
    else:
        snapshot=Path(a.snapshot).resolve()
        from humanlm_project.runpod_recovery import verify
        proof=verify(snapshot,cfg,source_identity()['sha256']);destination=f'/workspace/humanlm-cache/recovery/{snapshot.name}'
        remote(ssh,target,['mkdir','-p',destination])
        subprocess.run(['rsync','-a','--partial','--info=progress2','-e',shell,str(snapshot)+'/',target+':'+destination+'/'],check=True)
        remote(ssh,target,['python3','/workspace/cs329h-runpod/scripts/runpod.py','restore',destination])
        print('Restored full state. Reconcile API/lease cost, then explicit --resume-step '+str(proof['step']))
if __name__=='__main__':main()
