"""Pack a source-only tree with allowlist/hash receipt; no env, data or weights."""
import hashlib,json,re,tarfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
ALLOWED=('src','evaluation','infra','research','scripts','tests','docs')
SUFFIXES={'.py','.sh','.md','.txt','.json','.yaml','.yml','.jinja','.toml'}

def files():
    selected=[]
    for directory in ALLOWED:
        for p in (ROOT/directory).rglob('*'):
            if not p.is_file() or p.is_symlink() or '__pycache__' in p.parts or p.suffix not in SUFFIXES and p.name not in ('LICENSE','NOTICE','COPYING'):continue
            if any(part in ('data','artifacts','outputs','weights','checkpoints','.env') for part in p.relative_to(ROOT).parts):continue
            if 'authorization' in p.name.lower() or p.name.endswith('.authorized.json'):continue
            selected.append(p)
    selected += [ROOT/n for n in ('pyproject.toml','uv.lock','README.md','.gitignore','.gitattributes') if (ROOT/n).is_file()]
    selected += [ROOT/'configs/training_judges.json',ROOT/'configs/hf_archive.json']
    for p in selected:
        if p.stat().st_size>2*1024**2:raise RuntimeError('Unexpectedly large source file: '+str(p.relative_to(ROOT)))
        content=p.read_text(errors='replace')
        if re.search(r'(?:sk-or-v1-[a-f0-9]{32,}|hf_[A-Za-z0-9]{25,})',content):raise RuntimeError('Potential literal credential; inspect file '+str(p.relative_to(ROOT)))
    return sorted(set(selected))

def main():
    paths=files();out=ROOT/'artifacts/research-code.tar.gz';out.parent.mkdir(exist_ok=True)
    with tarfile.open(out,'w:gz') as archive:
        for p in paths:archive.add(p,arcname=str(p.relative_to(ROOT)),recursive=False)
    receipt={'files':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
             'archive_bytes':out.stat().st_size,'archive_sha256':hashlib.sha256(out.read_bytes()).hexdigest(),
             'contains_weights':False,'contains_data':False,'contains_env':False}
    (out.parent/'research-code.receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps({k:v for k,v in receipt.items() if k!='files'}))
if __name__=='__main__':main()
