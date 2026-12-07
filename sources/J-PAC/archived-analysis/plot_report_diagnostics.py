"""Plot saved J-PAC metrics only. No GPU, model or Judge calls."""
import argparse,csv,json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
p=argparse.ArgumentParser();p.add_argument("--root",type=Path,required=True);a=p.parse_args()
d=a.root/"analysis";o=d/"figures";o.mkdir(exist_ok=True)
rows=list(csv.DictReader((d/"diagnostics/PAC_task_metrics_by_step.csv").open()))
wins=json.loads((d/"diagnostics/PAC_sampling_windows.json").read_text())["windows"]
tasks=["stance","emotion","belief","value","goal","communication","response"]
colors=dict(zip(tasks,plt.get_cmap("tab10").colors))
def observed_window_mean(records,window,key):
 vals=[float(r[key]) for r in records if window["steps"][0]<=int(r["step"])<=window["steps"][1] and r[key]!=""]
 return sum(vals)/len(vals) if vals else float("nan")
fig,axes=plt.subplots(2,2,figsize=(12,8),layout="constrained")
for t in tasks:
 c=colors[t];xx=[sum(w["steps"])/2 for w in wins]
 axes[0,0].plot(xx,[w["tasks"][t]["groups"]/w["total_stage_groups"] for w in wins],marker="o",label=t,color=c)
 axes[0,1].plot(xx,[w["tasks"][t]["mean_utility"] for w in wins],marker="o",color=c)
 if t!="response":axes[1,0].plot(xx,[w["tasks"][t]["mean_raw_output_words"] for w in wins],marker="o",color=c)
 tt=[r for r in rows if r["task"]==t]
 axes[1,1].plot(xx,[observed_window_mean(tt,w,"zero_variance_rate") for w in wins],marker="o",color=c)
titles=["Realized task allocation (25-step windows)","Learnability/progress utility (window mean)","State output length (training raw words)","Zero-variance rate (observed-step window mean)"]
ylabs=["Fraction of training groups","Utility","Words per candidate","Rate"]
for ax,title,y in zip(axes.flat,titles,ylabs):
 ax.set(title=title,xlabel="Training step",ylabel=y);ax.axvline(50.5,color="black",ls=":",lw=1);ax.grid(alpha=.2)
axes[0,0].axhline(1/7,color="gray",ls="--",lw=1);axes[0,0].yaxis.set_major_formatter(PercentFormatter(1))
axes[1,1].yaxis.set_major_formatter(PercentFormatter(1))
handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc="outside lower center",ncol=7)
fig.suptitle("J-PAC-7: recorded sampling and training diagnostics; adaptive sampling starts at step 51")
for ext in ["png","pdf"]:fig.savefig(o/("PAC_sampling_diagnostics."+ext),dpi=180)
plt.close(fig)
x=json.loads((d/"endpoints/results.json").read_text())
fig,axes=plt.subplots(1,3,figsize=(12,3.5),layout="constrained")
for ax,m in zip(axes,["R","S","D"]):
 for pref,label,marker in [("JPAC7-","J-PAC-7","o"),("Jorig","J-orig","s")]:
  ss=sorted(int(k[len(pref):]) for k in x["means"] if k.startswith(pref))
  ax.plot(ss,[x["means"][pref+str(s)][m]["mean"] for s in ss],marker=marker,label=label)
 ax.axvline(50.5,color="black",ls=":",lw=1);ax.set(xlabel="Training step",ylabel=m,title=m+" fixed500 validation");ax.grid(alpha=.2)
axes[0].legend();fig.suptitle("Single training run per condition; descriptive means, not a causal PAC estimate")
for ext in ["png","pdf"]:fig.savefig(o/("fixed500_RSD_trajectories."+ext),dpi=180)
plt.close(fig)
print(json.dumps({"figures":[str(z) for z in sorted(o.iterdir())],"new_model_or_Judge_calls":0}))
