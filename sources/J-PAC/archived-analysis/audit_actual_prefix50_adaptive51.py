from pathlib import Path
import json,sys,time,collections
P=Path('/workspace/cs329h-j-pac7-v1');sys.path.insert(0,str(P/'src'))
from humanlm_project.io import digest
R=Path('/workspace/humanlm-cache/research/rq4-j-pac7-v1/runs/rq4-j-pac7-q-native-v1')
C=Path('/workspace/j-pac7-v1-control')
sampler=json.loads((R/'j_pac7_sampler.json').read_text());expected=sampler['indices'][:1600]
baseline=json.loads((P/'research/experiments/rq4/j_pac7/j-orig-control.json').read_text())['sampling']
batches=[];observed_matches=[]
for step in range(1,51):
 v=json.loads((R/'pac_diagnostics'/f'{step:04d}.json').read_text())
 batches.append([r['dataset_index'] for r in v['planned_batch']])
 groups={}
 for row in v['trajectory_rows']:groups.setdefault(row['group_key'],[]).append(row)
 actual=collections.Counter((rows[0]['sample_id'],rows[0]['task']) for rows in groups.values())
 planned=collections.Counter((row['sample_id'],row['task']) for row in v['planned_batch'])
 assert len(groups)==32 and all(len(rows)==4 for rows in groups.values()) and actual==planned
 observed_matches.append(step)
assert sum(batches,[])==expected and digest(expected)==baseline['ordered']
v=json.loads((R/'pac_diagnostics/0051.json').read_text())
assert v['phase']=='adaptive' and sum(v['allocation'].values())==32 and len(v['thompson_draws'])==20
uniform=sum(x['uniform'] for x in v['tasks'].values());adaptive=sum(x['adaptive'] for x in v['tasks'].values())
assert (uniform,adaptive)==(12,20)
assert all(x['planned']==x['observed'] for x in v['tasks'].values())
p=R/'preserved/global_step_50'
required=[p/'actor'/f'{stem}_world_size_8_rank_{i}.pt' for stem in ['model','optim','extra_state'] for i in range(8)]+[p/'data.pt']
assert all(f.is_file() and f.stat().st_size>0 for f in required)
proof={'checked_unix':time.time(),'native_prefix50_ordered_sha256':digest(expected),'matches_frozen_Jorig_ordered_prefix':True,'groups':1600,'rollout_groups_observed_match_plans_all50':True,'four_candidates_each_group':True,'full50_required_files':25,'full50_all_nonempty':True,'full50_bytes':sum(f.stat().st_size for f in required),'adaptive51_allocation':v['allocation'],'adaptive51_uniform':uniform,'adaptive51_thompson':adaptive,'adaptive51_draws':20,'adaptive51_observed_matches_plan':True,'new_model_or_Judge_calls':0,'actual_GPU_resume_test':False}
(C/'actual_prefix50_adaptive51_proof.json').write_text(json.dumps(proof,indent=2)+'\n')
print(json.dumps(proof))
