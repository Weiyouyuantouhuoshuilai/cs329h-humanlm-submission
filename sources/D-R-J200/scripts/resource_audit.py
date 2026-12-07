"""Bounded public metadata inspection only; no model weights or test examples."""
import json
import time
import urllib.request
from huggingface_hub import HfApi
from humanlm_project.io import write_json
started=time.time()
urls={
"model_refs":"https://huggingface.co/api/models/snap-stanford/humanlm-opinion/refs",
"model_history":"https://huggingface.co/api/models/snap-stanford/humanlm-opinion/commits/main",
}
report={"started_utc_epoch":started,"requests":{}}
for name,url in urls.items():
    try:
        with urllib.request.urlopen(url,timeout=20) as f:
            data=json.load(f)
        report["requests"][name]={"url":url,"data":data}
    except Exception as e:
        report["requests"][name]={"url":url,"error_type":type(e).__name__}
api=HfApi()
report["related_models"]=[m.id for m in api.list_models(author="snap-stanford",search="humanlm",limit=50)]
report["related_datasets"]=[d.id for d in api.list_datasets(author="snap-stanford",search="humanlm",limit=50)]
report["elapsed_seconds"]=time.time()-started
report["conclusion"]="Initial bounded public search only; unlisted/private artifacts and unexamined weight revisions remain unresolved."
write_json("docs/checkpoint_resource_audit.json",report)
print(json.dumps({"models":report["related_models"],"datasets":report["related_datasets"],"elapsed":report["elapsed_seconds"]},indent=2))
