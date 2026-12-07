"""Haiku 4.5 direct transport for native evaluation prompts/parsers; no prompt changes."""
import os,time,uuid,json,math,pathlib
def complete(prompt,cfg,task):
 from humanlm_project.budget import api_ledger,BudgetExceeded
 from humanlm_project.io import append_jsonl,write_json,digest
 from humanlm_project.api_throttle import acquire,gate_path,reject,RateLimitRejected
 from humanlm_project.llm_gateway import GatewayAccessError
 import requests
 if cfg['model']!='anthropic/claude-haiku-4.5' or cfg['max_tokens']!=4096 or cfg['temperature']!=0:raise ValueError('Expected original Haiku4.5 eval config')
 out=pathlib.Path(os.environ['HUMANLM_RUN_DIR']);deadline=float(os.environ['HUMANLM_EVALUATION_DEADLINE_UNIX'])
 if time.time()>=deadline:raise BudgetExceeded('Closed evaluation deadline')
 upper=((len(prompt.encode())+1024)*cfg['input_usd_per_million']+cfg['max_tokens']*cfg['output_usd_per_million'])/1e6*cfg.get('fee_buffer',1)
 attempt='judge-'+uuid.uuid4().hex;ledger=api_ledger(out);ledger.reserve_cost(attempt,upper,'judge')
 append_jsonl(out/'judge_attempts.jsonl',{'attempt_id':attempt,'task':task,'reserved_usd':upper,'transport':'anthropic_direct'})
 key='anthropic-direct/claude-haiku-4-5-20251001';wait=acquire(gate_path(out),key,int(os.environ.get('HUMANLM_EVALUATION_RPM','240')),deadline=deadline);start=time.monotonic()
 payload={'model':'claude-haiku-4-5-20251001','max_tokens':4096,'temperature':0,'messages':[{'role':'user','content':prompt}]}
 response=requests.post('https://api.anthropic.com/v1/messages',headers={'x-api-key':os.environ['ANTHROPIC_API_KEY'],'anthropic-version':'2023-06-01','content-type':'application/json'},json=payload,timeout=(15,min(180,max(.001,deadline-time.time()))))
 data=response.json();headers={k:v for k,v in response.headers.items() if k.startswith('anthropic-ratelimit-') or k.lower()=='retry-after'}
 write_json(out/'judge_raw'/(attempt+'.json'),{'prompt':prompt,'response':data,'actual_transport':'anthropic_direct','request_model':payload['model'],'rate_headers':headers})
 if response.status_code==429 and not data.get('usage'):
  ledger.settle(attempt,0);reject(gate_path(out),key,str(data.get('error',{}).get('message','')),response.headers.get('retry-after'))
  append_jsonl(out/'judge_rejections.jsonl',{'attempt_id':attempt,'task':task,'http_status':429,'actual_usd':0,'rate_headers':headers});raise RateLimitRejected('Anthropic429, retry without fake zero')
 if response.status_code!=200:
  if response.status_code in (400,401,402,403,404):raise GatewayAccessError(response.status_code,'Anthropic access rejected; private raw retained')
  raise RuntimeError('AnthropicHTTP'+str(response.status_code))
 usage=data['usage'];cost=(usage.get('input_tokens',0)*1+usage.get('output_tokens',0)*5+usage.get('cache_creation_input_tokens',0)*1.25+usage.get('cache_read_input_tokens',0)*.1)/1e6
 ledger.settle(attempt,cost*cfg.get('fee_buffer',1))
 if data.get('model')!=payload['model']:raise GatewayAccessError(502,'Actual Haiku snapshot mismatch')
 raw=''.join(v['text'] for v in data.get('content',[]) if v.get('type')=='text')
 append_jsonl(out/'judge_metrics.jsonl',{'attempt_id':attempt,'task':task,'latency_seconds':time.monotonic()-start,'usage':usage,'actual_usd':cost,'ledger_usd':cost*cfg.get('fee_buffer',1),'cost_basis':'Anthropic actual token usage at published rates; no invoice returned','rate_gate_wait_seconds':wait,'judge_config_sha256':digest(cfg),'transport':'anthropic_direct','provider':'Anthropic','actual_model':data['model'],'rate_headers':headers})
 if data.get('stop_reason')!='end_turn':raise RuntimeError('Incomplete Haiku output; no fabricated scores')
 return raw
