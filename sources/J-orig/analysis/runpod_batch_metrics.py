"""Pair existing batchloss/rewards/taskmetrics/GPU samples. No model/API calls."""
import argparse,csv,json,statistics
from datetime import datetime,timezone
from pathlib import Path

def rows(path):return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()] if Path(path).exists() else []
def build(run,output):
    run=Path(run);output=Path(output);output.mkdir(parents=True,exist_ok=True)
    training={x['global_step']:x for x in rows(run/'train_metrics.jsonl')}
    tasks={(x['global_step'],x['task']):x for x in rows(run/'task_metrics.jsonl')}
    samples=[]
    path=run/'gpu_samples.csv'
    if path.exists():
        for x in csv.reader(path.open()):
            try:
                timestamp=datetime.strptime(x[0].strip(),'%Y/%m/%d %H:%M:%S.%f').replace(tzinfo=timezone.utc).timestamp()
                samples.append((timestamp,*[float(v.strip()) for v in x[1:]]))
            except (ValueError,IndexError):continue
    mapping={'policy_loss':'actor/pg_loss','reference_kl':'actor/kl_loss','gradient_norm':'actor/grad_norm','learning_rate':'actor/lr','training_reward_mean':'critic/rewards/mean','training_reward_min':'critic/rewards/min','training_reward_max':'critic/rewards/max','step_seconds':'timing_s/step','save_seconds':'timing_s/save_checkpoint','rollout_seconds':'timing_s/gen','update_actor_seconds':'timing_s/update_actor','throughput':'perf/throughput','response_tokens_mean':'response_length/mean','response_tokens_max':'response_length/max','response_clip_ratio':'response_length/clip_ratio'}
    records=[]
    for step,row in sorted(training.items()):
        m=row['metrics'];record={'global_step':step,'invocation':row['invocation'],'resume_from':row.get('resume_from','')}
        record.update({name:m.get(key,0 if name=='save_seconds' else None) for name,key in mapping.items()})
        start=row['unix_time']-m.get('timing_s/step',0);gpu=[x for x in samples if start<=x[0]<=row['unix_time']]
        if gpu:
            record.update(gpu_util_mean=statistics.mean(x[2] for x in gpu),memory_controller_util_mean=statistics.mean(x[3] for x in gpu),vram_peak_gib=max(x[4] for x in gpu)/1024)
        groups=[]
        for task in ['stance','emotion','belief','value','goal','communication','response']:
            item=tasks.get((step,task))
            if item:
                for field in ['effective_reward_mean','zero_reward_rate','zero_variance_group_rate','mean_group_range','groups','rollouts']:record[task+'/'+field]=item[field]
                groups.append(item)
        if groups:
            record['zero_variance_group_fraction']=sum(x['groups']*x['zero_variance_group_rate'] for x in groups)/sum(x['groups'] for x in groups)
        records.append(record)
    fields=list(dict.fromkeys(k for row in records for k in row))
    with (output/'batch_metrics.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(records)
    summary={'latest_step':max(training,default=0),'recorded_batches':len(records),'mean_non_save_step_seconds':statistics.mean(x['step_seconds']-x['save_seconds'] for x in records) if records else None,'notes':['TrainingrewardusesexistingGPTJudgeandisin-sample;notfixed-panelHaikuvalidationalignment','MicrobatchlossesareaggregatedbyofficialVERL;noadditionalJudgecalls','Zero reward isnotnecessarilyformatfailure;formatvalidityisnotinferredfromzeros','GPUwindowincludesrollout/APIwait/update/checkpointtime'],'metrics':records[-3:]}
    (output/'batch_metrics_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    return {k:v for k,v in summary.items() if k!='metrics'}
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run-dir',required=True);parser.add_argument('--output-dir',required=True);a=parser.parse_args();print(json.dumps(build(a.run_dir,a.output_dir),indent=2))
