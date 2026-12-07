"""Keep generated Hydra logs outside the immutable runtime source fingerprint."""
import json,shutil,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
cfg=json.loads((ROOT/'configs/runpod/opinion_joint.json').read_text())
profile=json.loads((ROOT/'configs/runpod/platform.json').read_text())
source=ROOT/cfg['runtime_overlay']/'outputs'
dest=Path(profile['physical_cache'])/'hydra_outputs'/cfg['run_id']
if source.is_symlink():
    if source.resolve()!=dest.resolve():raise RuntimeError('UnexpectedHydraoutputlink')
else:
    if source.exists():
        if dest.exists():raise RuntimeError('ExistingHydralogsneedmanualmerge;neverdelete')
        dest.parent.mkdir(parents=True,exist_ok=True);shutil.move(str(source),str(dest))
    else:dest.mkdir(parents=True,exist_ok=True)
    source.symlink_to(dest,target_is_directory=True)
print('Hydralogsoutsideimmutabletrainingruntime',flush=True)
