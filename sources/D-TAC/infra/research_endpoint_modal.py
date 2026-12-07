"""Modal CPU companion for public Q/H endpoint evaluation. No import-time cloud calls."""
from pathlib import Path

class EndpointBackend:
    def __init__(self,root,secret_values,*,generation_concurrency=1):
        import modal
        from infra.research_modal_backend import ModalBackend
        self.base=ModalBackend(root,'cs329h-humanlm-training',single_use=True,generation_concurrency=generation_concurrency);self.app=self.base.app;self.volume=self.base.volume
        volume=self.volume
        root=Path(root)
        image=(modal.Image.debian_slim(python_version='3.12')
            .pip_install('huggingface-hub==0.36.0','transformers==4.51.3','pandas==2.2.3','pyarrow==19.0.1','requests==2.32.3','python-dotenv==1.0.1','jinja2==3.1.6','pyyaml==6.0.2','numpy==2.2.6')
            .add_local_dir(root/'src',remote_path='/workspace/src',copy=True,ignore=['**/__pycache__/**'])
            .add_local_dir(root/'evaluation',remote_path='/workspace/evaluation',copy=True,ignore=['**/__pycache__/**'])
            .add_local_dir(root/'external/humanlm/humanlm',remote_path='/workspace/recipe',copy=True)
            .add_local_file(root/'research/assets_archive.json',remote_path='/workspace/assets_archive.json',copy=True)
            .env({'PYTHONPATH':'/workspace/src:/workspace/evaluation','HUMANLM_ENDPOINT_BACKEND':'modal',
                'HUMANLM_PARSER_SOURCE':'/workspace/recipe/reward_function.py','HUMANLM_OFFICIAL_UTILS':'/workspace/recipe/utils.py',
                'HF_HUB_DISABLE_TELEMETRY':'1','HF_HOME':'/tmp/humanlm-endpoint-hf','HF_XET_CACHE':'/tmp/humanlm-endpoint-xet','HF_HUB_DISABLE_XET':'1'}))
        secrets=[modal.Secret.from_dict({k:secret_values[k] for k in ('HF_TOKEN','ANTHROPIC_API_KEY')})]
        @self.app.function(image=image,cpu=2,memory=8192,timeout=1800,retries=0,max_containers=1,scaledown_window=5,volumes={'/workspace/humanlm-cache':volume},secrets=secrets,serialized=True)
        def inspect(spec):
            import os,time,json,hashlib,tarfile
            from pathlib import Path
            import pandas as pd
            from huggingface_hub import hf_hub_download
            if not spec.get('approved') or spec['budget_proposal_usd']['total']!=100 or time.time()>=spec['deadline_unix']:raise PermissionError('Unapproved/expired endpoint scope')
            volume.reload();out=Path('/workspace/humanlm-cache/research')/spec['stage_id'];out.mkdir(parents=True,exist_ok=True)
            panel=Path('/workspace/humanlm-cache'+spec['panel']['source_modal_path']);df=pd.read_parquet(panel)
            index=json.loads(Path('/workspace/assets_archive.json').read_text())['audit']
            archive=Path(hf_hub_download(index['repo_id'],index['path']+'/audit_source.tar.gz',repo_type='dataset',revision=index['revision'],token=os.environ['HF_TOKEN'],local_dir=out/'archive'))
            with archive.open('rb') as stream:sha=hashlib.file_digest(stream,'sha256').hexdigest()
            if sha!=index['files']['audit_source.tar.gz']['sha256']:raise ValueError('Source archive hash mismatch')
            with tarfile.open(archive,'r:gz') as tf:
                entries=[x for x in tf if x.isfile() and x.name.endswith('BACKUP_CONTENTS.json')]
                if len(entries)!=1:raise ValueError('Ambiguous archive member index')
                contents=json.load(tf.extractfile(entries[0]))
            from humanlm_project.io import write_json
            write_json(out/'backup_contents.json',contents)
            result={'stage_id':spec['stage_id'],'rows':len(df),'columns':list(df.columns),'first_row_types':{str(k):type(v).__name__ for k,v in df.iloc[0].items()},'identity_members':{k:v for k,v in contents['files'].items() if '/identity/' in '/'+k},'source_archive_verified':True,'panel_file_sha256':hashlib.sha256(panel.read_bytes()).hexdigest()}
            write_json(out/'inspect.json',result);volume.commit();return result
        generate=self.base.fn;probe=self.base.probe_fn
        @self.app.function(image=image,cpu=2,memory=8192,timeout=86400,retries=0,max_containers=1,scaledown_window=5,volumes={'/workspace/humanlm-cache':volume},secrets=secrets,serialized=True)
        def run(spec):
            import time,json,modal
            from pathlib import Path
            from humanlm_project.io import read_json,write_json,digest
            from humanlm_project.budget import Ledger
            from humanlm_project.research_execution import reserve_once
            from humanlm_project.research_endpoint import scope,status,prepare,score_and_analyze
            volume.reload();root=scope(spec)
            ledger=Ledger(root/'stage_budget.json',limit=100,reserve=0,strict_limit=True)
            for key,amount in [('modal_gpu_compute',15),('modal_cpu_setup_scoring',10),('incremental_storage_transfer',5)]:reserve_once(ledger,key,amount,key)
            volume.commit()
            try:
                if (root/'preparation.json').is_file():
                    prep=read_json(root/'preparation.json')
                    for name,path in prep['manifests'].items():
                        manifest=read_json(path)
                        from humanlm_project.io import read_jsonl
                        if digest(read_jsonl(Path(path).parent/'generation_requests.jsonl'))!=manifest['requests_sha256']:raise ValueError('Prepared requests changed during resume')
                        model=read_json(root/(name+'.model_verified.json'))
                        if model['status']!='passed' or model['revision']!=spec['models'][name]['revision']:raise ValueError('Model verification missing on resume')
                else:prep=prepare(spec,volume)
                compatibility=read_json(root/'compatibility_probe.json') if (root/'compatibility_probe.json').is_file() else probe.remote()
                expected=__import__('hashlib').sha256(Path('/workspace/recipe/reward_function.py').read_bytes()).hexdigest()
                if not compatibility.get('passed') or compatibility.get('gpu_count')!=0 or compatibility.get('parser_sha256')!=expected:raise ValueError('Modal CPU compatibility/parser probe failed')
                write_json(root/'compatibility_probe.json',compatibility);volume.commit()
                for name in ('Q','H'):
                    scope(spec);manifest_path=prep['manifests'][name];m=read_json(manifest_path);directory=Path(manifest_path).parent;receipt=directory/'gpu_call.json'
                    if receipt.exists():
                        record=read_json(receipt)
                        if record['manifest_sha256']!=digest(m):raise ValueError('Cross-manifest GPU receipt')
                        if not record.get('call_id'):raise RuntimeError('Uncertain prior GPU submission; reconcile before retry')
                        call_id=record['call_id'];call=modal.FunctionCall.from_id(call_id)
                    else:
                        write_json(receipt,{'state':'submission_inflight','manifest_sha256':digest(m),'call_id':None});volume.commit()
                        call=generate.spawn(manifest_path,digest(m));call_id=call.object_id
                        write_json(receipt,{'state':'submitted','manifest_sha256':digest(m),'call_id':call_id});volume.commit()
                    status(root,'generating',model=name,call_id=call_id);volume.commit()
                    while True:
                        scope(spec)
                        try:result=call.get(timeout=30);break
                        except modal.exception.FunctionTimeoutError:raise RuntimeError('GPU function timed out; preserve existing evidence')
                        except TimeoutError:continue
                    volume.reload();write_json(directory/'gpu_result.json',result);volume.commit()
                return score_and_analyze(spec,volume)
            except BaseException as exc:
                status(root,'stopped',error_type=type(exc).__name__,reason=str(exc)[:300]);volume.commit();raise
        @self.app.function(image=image,cpu=1,memory=4096,timeout=300,retries=0,max_containers=1,scaledown_window=5,volumes={'/workspace/humanlm-cache':volume},serialized=True)
        def audit(spec):
            import json,statistics,csv,io
            from humanlm_project.io import read_json,read_jsonl,write_json
            from humanlm_project.research_endpoint import scope
            from humanlm_project.identity import configure_manifest,canonicalize_target_authors
            from humanlm_project.research_endpoint_analysis import output_diagnostics,gpu_diagnostics
            volume.reload();root=scope(spec);configure_manifest(root/'restored/data/identity/manifest.json')
            samples=read_json(root/'v100/Q/samples.json')
            def authors(context):
                context=json.loads(context) if isinstance(context,str) else context
                return [(json.loads(m['metadata']) if isinstance(m['metadata'],str) else m['metadata']).get('author') for m in context]
            changed=sum(authors(s['prompt'])!=authors(canonicalize_target_authors(s,split='evaluation')['prompt']) for s in samples)
            prep=read_json(root/'preparation.json');original=prep['identity_changed_in_first100'];prep['identity_changed_in_first100']=changed
            prep['identity_counter_definition']='examples with a context author identifier changed; metadata serialization differences excluded'
            write_json(root/'preparation.json',prep)
            result={'identity_affected_examples':changed,'sample_count':len(samples),'preliminary_counter_corrected_from':original,'prompt_or_generation_or_score_changed':False,'models':{}}
            for name in ('Q','H'):
                d=root/'v100'/name;gens=read_jsonl(d/'generations.jsonl')
                if len(gens)!=len(samples)*7:raise ValueError('Wait for both complete endpoints before auditing')
                stats=output_diagnostics(gens,len(samples));telemetry=gpu_diagnostics((d/'gpu_samples.csv').read_text())
                result['models'][name]={'output_diagnostics':stats,**telemetry,'generation_result':read_json(d/'generation_result.json')}
            write_json(root/'diagnostic_audit.json',result);volume.commit();return result
        @self.app.function(image=image,cpu=1,memory=4096,timeout=600,retries=0,max_containers=1,scaledown_window=5,volumes={'/workspace/humanlm-cache':volume},serialized=True)
        def analyze(spec):
            from humanlm_project.io import read_json,read_jsonl,write_json,digest
            from humanlm_project.research_endpoint import scope
            from humanlm_project.research_endpoint_analysis import endpoint_comparison,output_diagnostics
            volume.reload();root=scope(spec)
            if read_json(root/'status.json')['phase']!='completed100':raise RuntimeError('Complete initial scoring before endpoint analysis')
            old=read_json(root/'v100/endpoint_summary.json');samples=read_json(root/'v100/Q/samples.json')
            if digest(samples)!=digest(read_json(root/'v100/H/samples.json')):raise ValueError('Analysis panels differ')
            rows={name:read_json(root/'v100'/name/'combined_scores.json') for name in ('Q','H')}
            result=endpoint_comparison(rows['Q'],rows['H'],samples)
            result['budget']=old['budget'];result['output_diagnostics']={name:output_diagnostics(read_jsonl(root/'v100'/name/'generations.jsonl'),len(samples)) for name in ('Q','H')}
            result['preparation']=read_json(root/'preparation.json')
            if (root/'diagnostic_audit.json').exists():result['diagnostic_audit']=read_json(root/'diagnostic_audit.json')
            # All diagnostics below replay stored outputs/scores; zero Judge calls.
            from humanlm_project.research_endpoint_analysis import score_vectors,correlation
            from humanlm_project.research_analysis import paired_response_difference
            from humanlm_project.identity import configure_manifest,canonicalize_target_authors
            configure_manifest(root/'restored/data/identity/manifest.json')
            qvec,hvec=score_vectors(rows['Q'],samples),score_vectors(rows['H'],samples)
            def subset(ids,names):
                selected=[s for s in samples if s['sample_id'] in ids];output={'n':len(selected),'metrics':{}}
                for label in names:
                    def fake(table):return [{'sample_id':s['sample_id'],'metric':'response','status':'ok','scores':{'response':table[s['sample_id']][label]}} for s in selected if label in table[s['sample_id']]]
                    stat=paired_response_difference(fake(hvec),fake(qvec),selected)
                    paired=[s['sample_id'] for s in selected if label in qvec[s['sample_id']] and label in hvec[s['sample_id']]]
                    stat['Q_mean']=sum(qvec[i][label] for i in paired)/len(paired) if paired else None
                    stat['H_mean']=sum(hvec[i][label] for i in paired)/len(paired) if paired else None
                    output['metrics'][label]=stat
                return output
            triad={s['sample_id'] for s in samples if all(k in qvec[s['sample_id']] and k in hvec[s['sample_id']] for k in ('R','S_mean','D_mean'))}
            def authors(context):
                context=__import__('json').loads(context) if isinstance(context,str) else context
                return [(__import__('json').loads(m['metadata']) if isinstance(m['metadata'],str) else m['metadata']).get('author') for m in context]
            unaffected={s['sample_id'] for s in samples if authors(s['prompt'])==authors(canonicalize_target_authors(s,split='evaluation')['prompt'])}
            result['complete_triad_sensitivity']=subset(triad,['R','S_mean','D_mean'])
            result['identity_unaffected_sensitivity']=subset(unaffected,['R','S_mean','D_mean','D_communication'])
            gens={name:{g['sample_id']:g for g in read_jsonl(root/'v100'/name/'generations.jsonl') if g['task']=='communication'} for name in ('Q','H')}
            strict={i for i in gens['Q'] if all(gens[name][i]['parsed']['strict_format_valid'] for name in ('Q','H'))}
            result['communication_strict_only_sensitivity']=subset(strict,['D_communication'])
            def words(name,i):return len(gens[name][i]['parsed']['value'].split())
            result['communication_length_associations']={name:correlation([(words(name,i),table[i]['D_communication']) for i in table if 'D_communication' in table[i]]) for name,table in [('Q',qvec),('H',hvec)]}
            result['communication_length_associations']['delta_words_vs_delta_D']=correlation([(words('H',i)-words('Q',i),hvec[i]['D_communication']-qvec[i]['D_communication']) for i in qvec if 'D_communication' in qvec[i] and 'D_communication' in hvec[i]])
            from humanlm_project.research_scoring import parse_result
            errors={};details=[];missing=[]
            for filename in root.glob('v100/*/scoring/*/score_errors.jsonl'):
                for row in read_jsonl(filename):
                    rawfile=filename.parent/'judge_raw'/(row['attempt_id']+'.json')
                    if not rawfile.exists():continue
                    try:parse_result(read_json(rawfile)['raw'],{'generation':{'task':row['task']},'metric':row['metric']})
                    except Exception as exc:
                        reason=type(exc).__name__+': '+str(exc);errors[reason]=errors.get(reason,0)+1
                missing.extend(read_json(filename.parent/'missing.json') if (filename.parent/'missing.json').exists() else [])
            result['technical_scoring']={'requested_jobs':1600,'accepted_jobs':sum(map(len,rows.values())),'missing_jobs':len(missing),'replayed_error_reasons':errors,'missing_by_model_metric':[{ 'model':p['model_identity'],'metric':p['metric'],'reason':p['reason']} for p in missing]}
            write_json(root/'v100/endpoint_summary.json',result)
            report=['# RQ1. Released Q/H endpoints on the first 100 historical examples','',f"The same historical panel includes {len(samples)} examples and {result['users']} users. Q is the pinned Qwen3-8B initialization. H is the released step-175 checkpoint.",'',
                '|Outcome|Q paired mean|H paired mean|H−Q|95% user-cluster interval|Post-cluster sensitivity interval|Paired n|','|---|---:|---:|---:|---|---|---:|']
            def fmt(value):return 'Missing' if value is None else f'{value:.5f}'
            for metric,v in result['metrics'].items():report.append('|'+metric+'|'+fmt(v['Q_paired_mean'])+'|'+fmt(v['H_paired_mean'])+'|'+fmt(v['difference_left_minus_right'])+'|'+str(v['user_cluster_95_ci'])+'|'+str(v.get('post_cluster_95_ci'))+'|'+str(v['paired_n'])+'|')
            report+=['','## Interpretation','','R measures overall response alignment. S measures the six states expressed in the response. D measures whether separately predicted states are consistent with the observed human response. S and D means require all six scores. Missing scores are left missing. D measures consistency with a response, which is observable.',
                'This comparison uses a common protocol at two public endpoints. The exact step-0 artifact and the D.10 penalty from the original run are unknown. The intervals describe sample uncertainty conditional on these runs. Per-dimension intervals and correlations are exploratory.',
                'See endpoint_summary.json for correlations, paired changes, missingness, output length and format, and GPU diagnostics. Original outputs and Judge records remain on Modal.']
            (root/'v100/REPORT_ZH.md').write_text('\n'.join(report)+'\n');volume.commit();return result
        @self.app.function(image=image,cpu=1,memory=2048,timeout=90,retries=0,max_containers=1,scaledown_window=5,volumes={'/workspace/humanlm-cache':volume},serialized=True)
        def progress(spec):
            import json,time
            from pathlib import Path
            volume.reload();root=Path('/workspace/humanlm-cache/research')/spec['stage_id']
            if spec.get('approved') is not True or spec['stage_id']!='rq1-public-qh-20261130':raise PermissionError('Endpoint scope required')
            def rows(path):
                output=[]
                if path.exists():
                    with path.open() as stream:
                        for line in stream:
                            try:output.append(json.loads(line))
                            except json.JSONDecodeError:pass
                return output
            metrics=rows(root/'api/judge_metrics.jsonl');attempts=rows(root/'api/judge_attempts.jsonl')
            accepted=sum(len(rows(p)) for p in root.glob('v100/*/scoring/*/scores.jsonl'))
            errors={}
            for path in root.glob('v100/*/scoring/*/score_errors.jsonl'):
                for row in rows(path):errors[row['error_type']]=errors.get(row['error_type'],0)+1
            elapsed=time.time()-1796064728.1405227
            result={'accepted_logical_jobs':accepted,'nominal_jobs':1600,'api_attempts':len(attempts),'charged_api_calls':len(metrics),'settled_api_usd':sum(row['actual_usd'] for row in metrics),'score_errors':errors,'elapsed_minutes':elapsed/60,'accepted_jobs_per_minute':accepted*60/elapsed,'estimated_remaining_score_minutes':(1600-accepted)*elapsed/max(accepted,1)/60,'latest_rate_limit_headers':metrics[-1]['rate_limit_headers'] if metrics else None,'observed_unix':time.time()}
            try:result['ledger_entries']=len(json.loads((root/'stage_budget.json').read_text())['entries'])
            except Exception as exc:result['ledger_read_error']=type(exc).__name__
            return result
        @self.app.function(image=image,cpu=1,memory=4096,timeout=1200,retries=0,max_containers=1,scaledown_window=5,volumes={'/workspace/humanlm-cache':volume},serialized=True)
        def rubric_audit(spec):
            from humanlm_project.research_judge_audit import run
            return run(spec,volume)
        @self.app.function(image=image,cpu=2,memory=8192,timeout=86400,retries=0,max_containers=1,scaledown_window=5,volumes={'/workspace/humanlm-cache':volume},secrets=secrets,serialized=True)
        def extend(spec,extension):
            from humanlm_project.research_endpoint_extension import run
            return run(spec,extension,volume,generate)
        self.extend_fn=extend
        @self.app.function(image=image,cpu=1,memory=4096,timeout=1200,retries=0,max_containers=1,scaledown_window=5,volumes={'/workspace/humanlm-cache':volume},serialized=True)
        def rubric_audit500(spec):
            from humanlm_project.research_judge_audit import run
            return run(spec,volume,panel_size=500)
        self.rubric_audit500_fn=rubric_audit500
        self.rubric_audit_fn=rubric_audit
        self.progress_fn=progress
        self.analyze_fn=analyze
        self.audit_fn=audit
        self.run_fn=run
        self.inspect_fn=inspect
        self.image=image;self.secrets=secrets
    def start(self):self.base.start()
    def close(self):self.base.close()
