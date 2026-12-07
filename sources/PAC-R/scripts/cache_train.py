"""Cache published train parquet only; never read test or issue a paid call."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from huggingface_hub import hf_hub_download
from humanlm_project.io import read_json, write_json
from humanlm_project.credentials import load_project_env
root=Path(__file__).resolve().parents[1]
credentials=load_project_env(root)
cfg=read_json(root/"configs/upstream.lock.json")["dataset"]
names=[f"data/train-{i:05d}-of-00003.parquet" for i in range(3)]
def download(name):
    path=hf_hub_download(cfg["repository"],name,repo_type="dataset",revision=cfg["revision"],token=credentials.get("HF_TOKEN",False))
    return {"file":name,"cache_path":path,"bytes":Path(path).stat().st_size}
records=list(ThreadPoolExecutor(3).map(download,names))
write_json(root/"data/train_cache_manifest.json",{"dataset":cfg,"files":records,"test_accessed":False})
print("Cached train bytes:",sum(r["bytes"] for r in records))
