import json,pathlib,time,statistics,subprocess
C=pathlib.Path("/workspace/jcn-control")
p=json.load((C/"live-metrics.json").open())
r={"utc":time.strftime("%H:%M:%S",time.gmtime()),"metrics_age_s":round(time.time()-p["unix_time"]),"training":{},"evaluation":{}}
for k,v in p["training"].items():
 r["training"][k]={"step":v["completed_step"],"step_s":round(v.get("median_recent_step_seconds",0),1),"latest":v.get("latest"),"log_age_s":round(v.get("latest_log_age_seconds",0))}
for k,v in p["evaluation"].items():
 d=pathlib.Path("/workspace/humanlm-cache/research/jcn-20261203/evaluations")/k
 f=d/"judge_rejections.jsonl"
 r["evaluation"][k]={"accepted":v["accepted_jobs"],"requested":v["requested_jobs"],"429":v["429_rejections"],"last_rejection_age_s":round(time.time()-f.stat().st_mtime) if f.exists() else None,"latency_s":round((v.get("recent_API_latency_median_s") or 0),2)}
r["cost"]=json.load((C/"cost-and-endpoints.json").open())
r["workflow"]=json.load((C/"CN-state.json").open())
rows=[]
with (C/"gpu-and-cost-monitor.jsonl").open() as f:
 for line in f:
  try:
   j=json.loads(line)
   if j["unix_time"]>=time.time()-120:rows.append(j)
  except Exception:pass
r["GPU_120s_mean"]={str(i):round(statistics.mean(x[f"gpu/{i}/compute_pct"] for x in rows),1) for i in range(8)} if rows else {}
r["GPU_now"]=subprocess.getoutput("nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader,nounits")
print(json.dumps(r))
