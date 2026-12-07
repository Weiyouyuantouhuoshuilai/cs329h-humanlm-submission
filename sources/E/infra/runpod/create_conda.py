"""Install an isolated Conda prefix under /workspace. No Pod or system Python changes."""
import hashlib,json,os,subprocess,urllib.request
from pathlib import Path
ROOT=Path('/workspace/setup');ROOT.mkdir(exist_ok=True)
VERSION='26.9.4-2'
URL='https://github.com/conda-forge/miniforge/releases/download/'+VERSION+'/Miniforge3-'+VERSION+'-Linux-x86_64.sh'
SHA256='bbaf16b3897da24c4be50315934ba74848f617b4495982841d6a0a60e0edbbdf'
installer=ROOT/'Miniforge3-Linux-x86_64.sh'
if not installer.exists():urllib.request.urlretrieve(URL,installer)
with installer.open('rb') as stream:actual=hashlib.file_digest(stream,'sha256').hexdigest()
if actual!=SHA256:raise RuntimeError('Miniforgeinstallerchecksumfailed')
(ROOT/'miniforge_provenance.json').write_text(json.dumps({'version':VERSION,'url':URL,'sha256':SHA256,'prefix':'/workspace/miniforge','python_environment':'/workspace/humanlm-env'},indent=2))
print('Miniforgeinstallerchecksumverified',flush=True)
if not Path('/workspace/miniforge/bin/conda').exists():subprocess.run(['bash',str(installer),'-b','-p','/workspace/miniforge'],check=True)
env={**os.environ,'CONDA_PKGS_DIRS':'/workspace/conda-pkgs','CONDA_ENVS_PATH':'/workspace/conda-envs'}
if not Path('/workspace/humanlm-env/bin/python').exists():
    lock=Path(__file__).resolve().parent/'conda-linux-64.lock.txt'
    command=['/workspace/miniforge/bin/conda','create','-y','-p','/workspace/humanlm-env']
    command+=['--file',str(lock)] if lock.exists() else ['python=3.12.12','pip','--override-channels','-c','conda-forge']
    subprocess.run(command,env=env,check=True)
print('WORKSPACE_CONDA_READY',flush=True)
