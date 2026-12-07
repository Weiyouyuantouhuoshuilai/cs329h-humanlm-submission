"""Join retained outputs to raw state scores; exclude VERL padding by identity."""
import hashlib
from .protocol import parse_generation,STATES

def retained_state_scores(validation,records,indices=None,checkpoint_step=None):
    indices=list(range(len(validation))) if indices is None else list(indices)
    kept=[];used=set()
    for i,row in zip(indices,validation):
        candidate=parse_generation(row["output"],"response","stop")["value"]
        sha=hashlib.sha256(candidate.encode()).hexdigest() if candidate is not None else None
        matches=[(j,r) for j,r in enumerate(records) if r["sample_index"]==i and r["generation_sha256"]==sha and (checkpoint_step is None or str(r.get("checkpoint_step",r.get("latest_saved_checkpoint_at_scoring")))==str(checkpoint_step))]
        if not matches:
            kept.append({"sample_index":i,"status":"missing","scores":None});continue
        j,match=matches[-1];used.add(j);kept.append({"sample_index":i,"status":"ok","scores":match["scores"],"generation_sha256":sha})
    good=[r for r in kept if r["status"]=="ok"]
    return {"panel_size":len(validation),"raw_score_records":len(records),"retained_score_records":len(good),"excluded_unretained_records":len(records)-len(used),
            "scores":kept,"means":{s:sum(r["scores"][s] for r in good)/len(good) for s in STATES} if good else {s:None for s in STATES}}
