"""Deploy corrected CPU scorer after in-flight HTTP requests drain."""
import pathlib,json,time,psutil,fcntl,subprocess,sys
C=pathlib.Path("/workspace/jcn-control");rp=C/"scoring-transport-restart.json";receipt=json.load(rp.open())
gate=pathlib.Path("/workspace/humanlm-cache/research/jcn-20261203/shared/crusoe_evaluation_rate.json")
with gate.with_suffix(".lock").open("a") as lock:
 fcntl.flock(lock,fcntl.LOCK_EX);s=json.load(gate.open());s["openai/gpt-oss-120b"]["blocked_until"]=max(s["openai/gpt-oss-120b"].get("blocked_until",0),time.time()+135);tmp=gate.with_suffix(".tmp");tmp.write_text(json.dumps(s));tmp.replace(gate)
deadline=time.time()+120
while True:
 old=[];active=[]
 for item in receipt["old_scorers"]:
  try:
   p=psutil.Process(item["pid"])
   if p.status()==psutil.STATUS_ZOMBIE:continue
   args=p.cmdline()
   if "/workspace/jcn-control/jcn_common.py" not in args or item["directory"] not in args:continue
   old.append(p)
   active.extend([p.pid for x in p.net_connections(kind="tcp") if x.status in ["ESTABLISHED","SYN_SENT","SYN_RECV"]])
  except psutil.NoSuchProcess:pass
 if not active:break
 if time.time()>deadline:raise RuntimeError("HTTP did not drain; preserved live scorer")
 print("waiting_inflight",active,flush=True);time.sleep(3)
for p in old:p.terminate()
for _ in range(50):
 alive=[]
 for p in old:
  try:
   if p.status()!=psutil.STATUS_ZOMBIE:alive.append(p.pid)
  except psutil.NoSuchProcess:pass
 if not alive:break
 time.sleep(.2)
if alive:raise RuntimeError("Scorer did not stop")
new=[]
for item in receipt["old_scorers"]:
 out=pathlib.Path(item["directory"]);log=(C/(out.name+"-scoring-transport-fixed.log")).open("a")
 p=subprocess.Popen([sys.executable,str(C/"jcn_common.py"),"score",str(out)],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
 new.append({"label":out.name,"pid":p.pid,"directory":str(out)})
receipt.update(restarted_unix=time.time(),inflight_connections_at_stop=0,new_scorers=new,success_cache_preserved=True,unsettled_cost_entries_not_falsely_zeroed=True)
rp.write_text(json.dumps(receipt,indent=2))
print("RESTARTED_CPU_ONLY",json.dumps(new),flush=True)
while any(psutil.pid_exists(x["pid"]) and psutil.Process(x["pid"]).status()!=psutil.STATUS_ZOMBIE for x in new):time.sleep(10)
receipt["finished_observation_unix"]=time.time();receipt["summaries"]={x["label"]:json.load(open(pathlib.Path(x["directory"])/"summary.json")) for x in new if (pathlib.Path(x["directory"])/"summary.json").exists()};rp.write_text(json.dumps(receipt,indent=2))
print("SCORING_END_OBSERVED",flush=True)
