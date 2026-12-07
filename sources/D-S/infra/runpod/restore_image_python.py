"""Restore pinned binary Python packages into workspace-only Conda; never alter Pod config."""
import concurrent.futures, hashlib, json, os, re, shutil, subprocess, tarfile, time
from pathlib import Path, PurePosixPath
import requests
DIGEST='sha256:ca9db41d4cc3a4510685e55961062851273c862d7f6c3e9752bcb85dbe5e31d8'
ROOT=Path('/workspace/pinned-image');CACHE=Path('/workspace/setup/oci-layers');ENV=Path('/workspace/humanlm-env')
ROOT.mkdir(exist_ok=True);CACHE.mkdir(parents=True,exist_ok=True)
session=requests.Session()
token=session.get('https://auth.docker.io/token',params={'service':'registry.docker.io','scope':'repository:verlai/verl:pull'},timeout=30).json()['token']
headers={'Authorization':'Bearer '+token,'Accept':'application/vnd.docker.distribution.manifest.v2+json'}
base='https://registry-1.docker.io/v2/verlai/verl/'
response=session.get(base+'manifests/'+DIGEST,headers=headers,timeout=30);response.raise_for_status()
if hashlib.sha256(response.content).hexdigest()!=DIGEST.split(':')[1]:raise RuntimeError('Manifestdigestmismatch')
manifest=response.json();(CACHE/'manifest.json').write_text(json.dumps(manifest,indent=2))
# OriginalCUDA/OSlayersarenotappliedtothehost. RecoverPythonwheelsandeditablevLLMsourceonly.
indices=[i for i in range(12,len(manifest['layers'])) if i not in (19,26,27,28,35)]
def download(i):
    layer=manifest['layers'][i];out=CACHE/(str(i)+'.tar.gz');expected=layer['digest'].split(':')[1]
    if out.exists():
        with out.open('rb') as stream:
            if hashlib.file_digest(stream,'sha256').hexdigest()==expected:return i
    temp=out.with_suffix('.partial');start=time.time();check=hashlib.sha256()
    with requests.get(base+'blobs/'+layer['digest'],headers=headers,stream=True,timeout=(30,120)) as response:
        response.raise_for_status()
        with temp.open('wb') as target:
            for chunk in response.iter_content(8*1024*1024):target.write(chunk);check.update(chunk)
    if check.hexdigest()!=expected:raise RuntimeError('Layerchecksumfailed')
    temp.replace(out);print(json.dumps({'downloaded_layer':i,'bytes':out.stat().st_size,'seconds':round(time.time()-start,2)}),flush=True);return i
with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:list(pool.map(download,indices))
selected=('usr/local/lib/python3.12/dist-packages','vllm','opt/vllm','usr/local/lib/libgdrapi')
for i in indices:
    marker=CACHE/(str(i)+'.extracted')
    if marker.exists():continue
    count=0
    with tarfile.open(CACHE/(str(i)+'.tar.gz'),'r:gz') as archive:
        for member in archive:
            name=member.name.lstrip('./')
            if not any(name==p or name.startswith(p+'/') or (p.endswith('libgdrapi') and name.startswith(p)) for p in selected):continue
            if '.git' in PurePosixPath(name).parts:continue
            dest=ROOT/name
            if not dest.parent.resolve().is_relative_to(ROOT.resolve()):raise RuntimeError('Extractionoutsideworkspace')
            if dest.name.startswith('.wh.'):
                old=dest.with_name(dest.name[4:])
                if old.exists() and old.is_dir():shutil.rmtree(old)
                elif old.exists() or old.is_symlink():old.unlink()
                continue
            member.name=name
            archive.extract(member,path=ROOT,filter='data');count+=1
    marker.write_text(str(count));print(json.dumps({'extracted_layer':i,'files':count}),flush=True)
# Wait only for the separately runningworkspaceConda installation.
for _ in range(180):
    if (ENV/'bin/python').exists():break
    time.sleep(2)
else:raise RuntimeError('Condaenvironmentnotready;seeconda_setup.log')
site=ROOT/'usr/local/lib/python3.12/dist-packages'
# Rebaseeditableinstallfinders/PTHpaths; do not create systemwide/vllm or alter systemPython.
for path in list(site.glob('*.pth'))+list(site.glob('__editable__*finder.py')):
    text=path.read_text()
    for prefix in ['/vllm','/opt/vllm']:
        if (ROOT/prefix.lstrip('/')).exists():
            text=re.sub(r"(['\"])"+re.escape(prefix)+r"(?=/|['\"])",lambda match:match.group(1)+str(ROOT/prefix.lstrip('/')),text)
    path.write_text(text)
conda_site=ENV/'lib/python3.12/site-packages'
(conda_site/'pinned_image.pth').write_text("import site;site.addsitedir("+repr(str(site))+")\n")
# Missing base-imagePython dependencies are installed later underConda's prefix, never systemPython.
proof={'source_image':DIGEST,'environment':str(ENV),'image_python_site':str(site),'system_python_modified':False,'pod_configuration_modified':False,'layers':indices}
(Path('/workspace/setup')/'python_image_recovery.json').write_text(json.dumps(proof,indent=2))
# Clean wheel reinstalls avoid staleoverlaidNumPy/SciPybinaries without changing theirversions.
subprocess.run([str(ENV/'bin/python'),'-m','pip','install','--force-reinstall','--no-deps','numpy==1.26.4','scipy==1.17.0'],check=True)
subprocess.run([str(ENV/'bin/python'),'-c','import torch,vllm,flash_attn; print(torch.__version__,vllm.__version__,flash_attn.__version__); print(torch.cuda.device_count())'],check=True)
print('PINNED_IMAGE_PYTHON_RESTORED',flush=True)
