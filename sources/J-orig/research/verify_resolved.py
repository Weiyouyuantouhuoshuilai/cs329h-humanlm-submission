"""CPU integration: real recipe shell -> captured argv -> resolved Hydra config."""
import argparse,json
from pathlib import Path
from humanlm_project.research import CONDITIONS,preset,TASKS
from humanlm_project.research_runtime import compile_launch,resolve_launch
from humanlm_project.io import digest

def verify(runtime,project,bindings):
    rows=[]
    for condition in CONDITIONS:
        for gpus in (4,8):
            c=preset(condition,'cpu-'+condition.lower()+'-'+str(gpus));c['resources']['gpu_ids']=list(range(gpus))
            if condition=='Com-penalty':c['science']['penalty']={'threshold_words':30,'coefficient':.05,'clip_zero':True,'invalid_policy':'native_zero'}  # synthetic interface fixture only
            b={**bindings,'runtime_root':str(runtime),'project_root':str(project)}
            if c['science']['initial_model']['repository']=='snap-stanford/humanlm-opinion':b['model_path']='/workspace/humanlm-cache/models/humanlm-opinion-175'
            spec=compile_launch(c,b);r=resolve_launch(spec);a=r['actor_rollout_ref'];t=r['trainer'];d=r['data']
            assert r['algorithm']['adv_estimator']=='grpo'
            assert d['train_batch_size']==32 and a['rollout']['n']==4
            assert a['actor']['ppo_mini_batch_size']==4 and a['actor']['ppo_epochs']==1
            assert a['model']['path']==b['model_path']
            assert a['actor']['optim']['lr']==1e-6 and a['actor']['optim']['lr_warmup_steps']==0
            assert a['actor']['optim']['lr_scheduler_type']=='constant'
            assert t['total_training_steps']==c['science']['horizon'] and t['n_gpus_per_node']==gpus
            assert t['resume_mode']=='disable' and t['test_freq']==-1 and not t['val_before_train']
            assert d['research']['active_tasks']==c['science']['active_tasks']
            assert d['research']['conditioning']==c['science']['conditioning']
            schema=json.loads((runtime/r['reward_model']['reward_kwargs']['state_config']).read_text())
            assert list(schema)==list(TASKS)
            rows.append({'condition':condition,'gpus':gpus,'resolved_sha256':digest(r),
                         'initial_repository':c['science']['initial_model']['repository'],'resolved_model_path':a['model']['path'],
                         'penalty_fixture_only':condition=='Com-penalty','horizon':t['total_training_steps'],'stop_step':c['execution']['stop_step'],
                         'active_tasks':d['research']['active_tasks'],'full_reward_tasks':list(schema),'passed':True})
    return {'checks':rows,'passed':len(rows),'trainer_started':False,'gpu_validation':'pending'}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--runtime',type=Path,required=True);p.add_argument('--bindings',type=Path,required=True)
    a=p.parse_args();root=Path(__file__).resolve().parents[1]
    print(json.dumps(verify(a.runtime.resolve(),root,json.loads(a.bindings.read_text())),indent=2))
