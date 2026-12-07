"""Core E1/E2 preparation and serial Pod runner. No cloud work during preparation."""
import argparse,copy,json,os,subprocess,sys
from pathlib import Path
from ..io import read_json,write_json,digest,read_jsonl
from ..research import Q,STATES
from .config import make_config,DIRECT_STEPS
from .jobs import training_plan
ROOT=Path(__file__).resolve().parents[3]
PANEL_SHA='2597e3c7dabc4c1bda7a16023a278a3d627937f032e00786a1492c3ce8243111'

def prepare(assets,bindings,output):
    """Build the core 200-step expert plans from the supplied assets and bindings."""
    out=Path(output)
    if out.exists():raise FileExistsError("Use a new bundle directory")
    root=assets['storage_root'];project=bindings['project_root']
    if not root.startswith('/workspace/') or not project.startswith('/workspace/'):
        raise ValueError('All execution payload paths stay on Pod')
    runs=[]
    for expert in ('E1','E2'):
        c=make_config(expert,'rq3-'+expert.lower()+'-q0-core200-v3',
                      gpu_ids=list(range(8)),initial_model=Q,horizon=276,stop_step=200)
        c['resources']['storage_root']=root
        data=root+'/data/'+expert.lower()
        b=copy.deepcopy(bindings)
        b.update(model_path=assets['model_path'],validation_size=500,ray_cpus=32,
                 train_file=data+'/train.parquet',val_file=data+'/validation500.parquet')
        a=copy.deepcopy(assets)
        a['recipe']=assets['training_recipe']
        plan=training_plan(c,b,a,continuous=True)
        # The watcher owns all exports, so train does not compete with it at step200.
        plan['nodes']=[n for n in plan['nodes'] if n['command'] in
                       ('prepare-training','freeze-training','preflight','train')]
        control=root+'/control/'+expert.lower()
        endpoint_root=root+'/endpoints/'+expert.lower()
        evaluation={'steps':list(DIRECT_STEPS),'states':list(STATES),'panel_size':500,
          'metrics':['R','S_six','D_six'],'label_prefix':expert+'_',
          'trained_tasks':c['science']['active_tasks'],'evaluation_tasks':['response',*STATES],
          'response_mode':'official_eval_only_unconditioned_same_expert',
          'initial_reuse_directory':assets.get('base_eval_directory') or
             (None if expert=='E1' else root+'/endpoints/e1/evaluations/E1_0'),
          'initialization':Q,'identity_fix':False}
        runs.append({'expert':expert,'config':c,'bindings':b,'training':plan,
                     'control':control,'data':endpoint_root,'evaluation':evaluation})
    result={'version':'E-core200-v3','runs':runs,'training_order':['E1','E2'],
      'training_mode':'serial_same_8_gpus_independent_Q_initializations',
      'formal_horizon':276,'execute_stop':200,'panel_sha256':PANEL_SHA,
      'assets':assets,'responder':{'initial_model':Q,'status':'deferred_not_scheduled'},
      'paid_execution_approved':False}
    out.mkdir(parents=True)
    write_json(out/'plan.json',result)
    for run in runs:
        d=out/run['expert'];d.mkdir()
        for name,value in [('config.json',run['config']),('bindings.json',run['bindings']),
                           ('training-plan.json',run['training']),('evaluation-plan.json',run['evaluation'])]:
            write_json(d/name,value)
    return {'bundle':str(out),'experts':['E1','E2'],'stop_each':200,
            'evaluations':list(DIRECT_STEPS),'paid_calls':0}

def verify_base(source,config,samples_file,recipe):
    """Reuse a complete Q0 endpoint only after verifying actual inputs and protocol."""
    from ..research_evaluation import requests_for,request_protocol_identity,reusable_generations
    from ..judge_profile import frozen_judges
    p=Path(source);old=read_json(p/'manifest.json');samples=read_json(samples_file)
    if any(old['model'].get(k)!=v for k,v in config['science']['initial_model'].items()):
        raise ValueError('Base model repository/revision differs')
    if digest(samples)!=PANEL_SHA or samples!=read_json(p/'samples.json'):
        raise ValueError('Expected exact historical validation500')
    proto,requests=requests_for(samples,old['model'],split='validation',
                               recipe=Path(recipe),tasks=['response',*STATES])
    if request_protocol_identity(proto)!=request_protocol_identity(old['protocol']):
        raise ValueError('Base prompt/decoding/parser/identity protocol differs')
    expected={q['cache_key'] for q in requests}
    previous=read_jsonl(p/'generation_requests.jsonl')
    if len(requests)!=3500 or expected!={q['cache_key'] for q in previous}:
        raise ValueError('Base generation requests differ')
    generations=reusable_generations(requests,read_jsonl(p/'generations.jsonl'))
    if len(generations)!=3500:raise ValueError('Base generation cache incomplete')
    rows=read_jsonl(p/'scores.jsonl');summary=read_json(p/'summary.json')
    if len(rows)!=summary['accepted'] or any(r['score_identity']['judge']!=
                                            frozen_judges()['evaluation'] for r in rows):
        raise ValueError('Base evaluation Judge or score coverage differs')
    return {'source':str(p),'same_raw500':True,'same_3500_requests':True,
            'score_count':len(rows),'missing_preserved':summary['missing'],
            'new_model_calls':0,'new_Judge_calls':0}

def run_bundle(bundle,authorization):
    """Run only on Pod, after a separate paid-stage authorization is supplied."""
    os.environ['HUMANLM_COMPUTE_BACKEND']='runpod'
    from ..research_execution import pod_only
    pod_only(ROOT)
    plan=read_json(Path(bundle)/'plan.json');assets=plan['assets'];watches=[]
    for run in plan['runs']:
        c=Path(run['control']);data=Path(run['data']);c.mkdir(parents=True,exist_ok=True)
        # Each control gets the approved stage file; new E2 still starts from Q.
        write_json(c/'stage.json',read_json(authorization))
        write_json(c/'config.json',run['config']);write_json(c/'bindings.json',run['bindings'])
        write_json(c/'evaluation-plan.json',run['evaluation'])
        panel=data/'inputs/validation500';panel.mkdir(parents=True,exist_ok=True)
        panel_file=panel/'samples.json'
        if not panel_file.exists():os.link(assets['validation_samples'],panel_file)
        env={**os.environ,'PYTHONPATH':str(ROOT/'src')}
        for node in run['training']['nodes']:
            command=node['command'];job={**node['job']}
            # Preparation uses training recipe; held-out evaluation uses official eval_only source.
            path=c/(node['id']+'.job.json');write_json(path,job)
            if command in ('preflight','train'):
                from ..research_runtime import compile_launch
                frozen=read_json(job['config_file']);bound=read_json(job['bindings_file'])
                stage=read_json(c/'stage.json')
                if not stage.get('approved') or frozen['run_id'] not in stage.get('allowed_runs',[]):
                    raise PermissionError('Approve this exact expert stage and run before execution')
                spec=compile_launch(frozen,bound)
                for action in ('preflight','train','export'):
                    stage.setdefault('actions',{})[action+'/'+frozen['run_id']]=spec['authorization_identity']
                stage.setdefault('training_stop_ceiling_by_run',{})[frozen['run_id']]=200
                stage.setdefault('export_steps_by_run',{})[frozen['run_id']]=[25,75,125,175,200]
                write_json(c/'stage.json',stage)
            if command=='train':
                q_receipt=read_json(assets['model_receipt'])
                write_json(c/'Q.model_receipt.json',q_receipt)
                frozen=read_json(job['config_file']);write_json(c/'config.json',frozen)
                write_json(c/'bindings.json',read_json(job['bindings_file']))
                log=(c/'evaluation-watch.log').open('a')
                proc=subprocess.Popen([sys.executable,str(ROOT/'scripts/watch_e_core.py'),
                    '--project',str(ROOT),'--control',str(c),'--data',str(data)],
                    stdout=log,stderr=subprocess.STDOUT,start_new_session=True,env=env)
                log.close();watches.append(proc)
            argv=[sys.executable,'-m','humanlm_project.research_jobs',command,'--job',str(path)]
            if command in ('preflight','train'):
                argv+=['--authorization',str(c/'stage.json'),'--execute']
            subprocess.run(argv,cwd=ROOT,env=env,check=True)
        base=Path(run['config']['resources']['storage_root'])/'runs'/run['config']['run_id']
        receipt=read_json(base/'latest_recovery_receipt.json')
        if receipt['step']!=200:
            raise RuntimeError('Stopped before200; preserve state and do not start the next expert')
    for proc in watches:
        if proc.wait()!=0:raise RuntimeError('Evaluation watcher failed; outputs preserved')

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='command',required=True)
    x=sub.add_parser('prepare');x.add_argument('--assets',required=True)
    x.add_argument('--bindings',required=True);x.add_argument('--output',required=True)
    x=sub.add_parser('run');x.add_argument('--bundle',required=True)
    x.add_argument('--authorization',required=True);x.add_argument('--execute',action='store_true')
    a=p.parse_args(argv)
    if a.command=='prepare':print(json.dumps(prepare(read_json(a.assets),read_json(a.bindings),a.output)))
    else:
        if not a.execute:p.error('Paid execution requires --execute and stage authorization')
        run_bundle(a.bundle,a.authorization)
if __name__=='__main__':main()
