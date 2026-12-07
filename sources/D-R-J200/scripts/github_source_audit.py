"""Audit source snapshots/history before private GitHub publication; never print secrets.

This is a project-specific release check, not a substitute for GitHub secret scanning.
The scanner reads credentials only to compare exact values in memory.
"""
import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path, PurePosixPath

PATTERNS = {
    'private_key_header': re.compile(rb'-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----'),
    'github_token': re.compile(rb'\b(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{40,})\b'),
    'huggingface_token': re.compile(rb'\bhf_[A-Za-z0-9]{25,}\b'),
    'api_secret': re.compile(rb'\bsk-(?:ant-|or-v1-|proj-|svcacct-)?[A-Za-z0-9_-]{32,}\b'),
    'modal_secret': re.compile(rb'\bas-[A-Za-z0-9_-]{24,}\b'),
    'aws_access_key': re.compile(rb'\b(?:AKIA|ASIA)[A-Z0-9]{16}\b'),
}
PAYLOAD_DIRS = {'.ssh','data','artifacts','outputs','output','checkpoints','weights','models','wandb',
                '.venv','.venv-local','external','__pycache__'}
PAYLOAD_SUFFIXES = {'.safetensors','.pt','.pth','.bin','.parquet','.arrow','.csv','.jsonl',
                    '.pem','.p12','.pfx','.key','.gz','.zip','.tar','.log'}


def excluded_path(name):
    p = PurePosixPath(name)
    if p.name == '.env.example':
        return None
    if p.name == '.env' or p.name.startswith('.env.'):
        return 'environment_secret_file'
    if set(p.parts) & PAYLOAD_DIRS:
        return 'payload_cache_or_dependency_directory'
    if p.suffix.lower() in PAYLOAD_SUFFIXES:
        return 'payload_or_key_extension'
    if p.name in {'id_rsa','id_ed25519','.netrc','.git-credentials','credentials.json','service-account.json'}:
        return 'credential_material'
    if 'authorization' in p.name.lower() or p.name.endswith('.authorized.json'):
        return 'nonportable_spending_authorization'
    if p.name == 'STATUS.md':
        return 'live_local_status'
    return None


def scan_content(body, known_secrets=()):
    issues = [name for name, pattern in PATTERNS.items() if pattern.search(body)]
    issues += ['matches_project_secret:' + key for key, secret in known_secrets if secret in body]
    if b'\0' in body:
        issues.append('binary_blob')
    if len(body) > 2 * 1024**2:
        issues.append('oversized_source_blob')
    return issues


def project_secrets(env_file):
    if not Path(env_file).exists():
        return []
    from dotenv import dotenv_values
    return [(k,v.encode()) for k,v in dotenv_values(env_file,interpolate=False).items()
            if v and len(v)>=12 and re.search(r'(TOKEN|API_KEY|SECRET|PASSWORD|PRIVATE_KEY)$',k)]


def audit(root, *, history=False, revision=None):
    root=Path(root).resolve();known=project_secrets(root/'.env')
    if revision:
        revision=subprocess.check_output(['git','rev-parse','--verify',revision+'^{commit}'],cwd=root,text=True).strip()
        entries=subprocess.check_output(['git','ls-tree','-r','-z',revision],cwd=root).decode().split('\0')
        modes={entry.split('\t',1)[1]:entry.split(' ',1)[0] for entry in entries if entry}
        names=list(modes)
    else:
        names=subprocess.check_output(['git','ls-files','-z'],cwd=root).decode().split('\0')
    files=[];excluded=[];findings=[]
    for name in filter(None,names):
        path=root/name;reason=excluded_path(name)
        if reason:
            excluded.append({'path':name,'reason':reason});continue
        if not revision and (not path.is_file() or path.is_symlink()):
            findings.append({'path':name,'reasons':['missing_or_symlink']});continue
        raw=subprocess.check_output(['git','show',revision+':'+name],cwd=root) if revision else path.read_bytes()
        issues=scan_content(raw,known)
        if revision and modes[name] not in ('100644','100755'):issues.append('unsupported_git_file_mode')
        if issues:findings.append({'path':name,'reasons':issues})
        try:raw.decode('utf-8')
        except UnicodeDecodeError:findings.append({'path':name,'reasons':['non_utf8_source']})
        files.append({'path':name,'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest(),
                      'mode':modes[name] if revision else ('100755' if path.stat().st_mode & 0o111 else '100644')})
    historical=[];blob_count=0
    if history:
        objects=subprocess.check_output(['git','rev-list','--objects','--all'],cwd=root,text=True).splitlines()
        proc=subprocess.Popen(['git','cat-file','--batch'],cwd=root,stdin=subprocess.PIPE,stdout=subprocess.PIPE)
        try:
            for line in objects:
                oid,_,name=line.partition(' ')
                proc.stdin.write((oid+'\n').encode());proc.stdin.flush()
                header=proc.stdout.readline().decode().split();size=int(header[2])
                body=proc.stdout.read(size);assert proc.stdout.read(1)==b'\n'
                if header[1]!='blob':continue
                blob_count+=1;issues=scan_content(body,known);reason=excluded_path(name)
                # Old spending approvals are excluded from the new snapshot, not secret findings.
                if reason and reason!='nonportable_spending_authorization':issues.append(reason)
                if issues:historical.append({'path':name,'object':oid,'reasons':issues})
        finally:proc.stdin.close();proc.wait()
    return {'passed':not findings and not historical,'files':files,'excluded':excluded,
            'findings':findings,'history_findings':historical,'history_blobs_checked':blob_count,
            'project_secret_values_compared':len(known),'secret_contents_logged':False,
            'source_revision':revision,
            'scope':'UTF8 source snapshot; history findings block publication until reconciled'}


def snapshot(root, destination, report):
    if not report['passed']:raise ValueError('Source audit failed; no publication snapshot created')
    root=Path(root).resolve();out=Path(destination).resolve()
    if out.exists():raise FileExistsError('Use a new source-only snapshot directory')
    for entry in report['files']:
        path=root/entry['path']
        raw=(subprocess.check_output(['git','show',report['source_revision']+':'+entry['path']],cwd=root)
             if report.get('source_revision') else path.read_bytes())
        if hashlib.sha256(raw).hexdigest()!=entry['sha256']:
            raise ValueError('Source changed during release; audit again')
        dest=out/entry['path'];dest.parent.mkdir(parents=True,exist_ok=True)
        dest.write_bytes(raw);dest.chmod(int(entry['mode'][-3:],8))
    return {'files':len(report['files']),'bytes':sum(f['bytes'] for f in report['files']),
            'destination':str(out),'contains_credentials_or_payload':False}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument('--history',action='store_true');p.add_argument('--revision',help='Publish a committed snapshot, leaving unrelated worktree edits private')
    p.add_argument('--report',type=Path,required=True)
    p.add_argument('--snapshot',type=Path);a=p.parse_args();report=audit(a.root,history=a.history,revision=a.revision)
    a.report.parent.mkdir(parents=True,exist_ok=True);a.report.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    result={k:v for k,v in report.items() if k not in ('files','excluded')}
    result.update(source_files=len(report['files']),excluded_files=len(report['excluded']))
    if a.snapshot:result['snapshot']=snapshot(a.root,a.snapshot,report)
    print(json.dumps(result,ensure_ascii=False,indent=2))
    raise SystemExit(0 if report['passed'] else 1)


if __name__=='__main__':main()
