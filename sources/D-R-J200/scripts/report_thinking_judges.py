"""Render only the small aggregate produced remotely; no raw downloads/API calls."""
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
NAMES={'qwen32_thinking':'Qwen3-32B thinking / SiliconFlow FP8','gptoss120_medium':'gpt-oss-120b medium / Crusoe BF16'}
STATES=['stance','emotion','belief','value','goal','communication']
def f(x):
 return '—' if x is None else str(x) if isinstance(x,int) else f'{x:.5f}' if isinstance(x,float) else str(x)
def interval(x):
 return '—' if not x else '['+', '.join(f(z) for z in x)+']'
def main():
 d=json.loads((ROOT/'artifacts/open-judge-thinking-summary.json').read_text());lines=['# Thinking Judge固定500：R、S、D完整比较（2026-12-01）','',
 '同一固定validation500、公开Base(Q)和HumanLM-Opinion175(H)输出及Haiku原始评分全部复用。没有新政策生成或训练。R=回复alignment；S=回复体现的六维state alignment；D=独立预测state的六维一致性。','',
 '每个Judge名义8000主评分+800重复（50例×两政策×8任务）。原生解析失败不记零；每张效应表使用该Judge和Haiku的Q/H四方共同有效样本，n可能不同。Haiku一致性不等于人类真值；本次没有人工盲审。','',
 'Qwen从DeepInfra共享池迁至SiliconFlow，同一权重/明确thinking/temp0.6/top_p0.95/top_k20/max16384，unsupported min_p=0省略。旧DeepInfra Qwen分数单独归档、不进入最终分数；其费用仍计入本阶段。gpt-oss始终Crusoe medium、temp0/max16384。与上轮模式比较存在服务商、解码及上限差异，不能将全部差异因果归于thinking。','']
 b=d['budget'];total=sum(x['actual_api_usd'] for x in d['billing'].values())
 lines += ['## 完整度与费用','', '|Judge|主评分/8000|覆盖率|确认API美元，含重复与退役尝试|重复R/S/D均值的有效配对n|','|---|---:|---:|---:|---|']
 for name,x in d['models'].items():
  repeat=x['repeats'];ns='/'.join(str(repeat[k]['n']) for k in ['R','S_mean','D_mean'])
  lines.append('|'+NAMES.get(name,name)+'|'+str(x['accepted_jobs'])+'|'+f(x['coverage'])+'|'+f(d['billing'][name]['actual_api_usd'])+'|'+ns+'|')
 lines+=['',f'确认API合计US${total:.5f}。账本含6%费用缓冲的API金额US${b["settled_api_usd"]:.5f}；CPU/存储预留US${b["compute_storage_reserved"]:.2f}；未知费用预留{len(b["pending"])}笔，上界US${sum(b["pending"].values()):.5f}。预算硬上限US${b["cap"]:.2f}。预留不是实付，历史其它stage约5.998美元单列。','',
 '原始输出、请求、错误和逐例统计在Modal Volume cs329h-humanlm-training:/research/open-judge-thinking-20261201；本地仅本报告和小型聚合。','']
 lines+=['## 本轮结论与使用建议','','优先将gpt-oss-120b medium作为后续低成本Judge候选：本轮全量可用、速度快于当前Qwen托管服务、R/D重复波动较小。它对S/D的变化判断仍明显不同于Haiku，采用后应冻结为单独协议并披露偏移。训练reward的四候选联合评分还需在P0首批检验，本轮未切换训练配置。','','增加thinking没有自动解决测量分歧。gpt-oss low本身也是推理配置；旧low的R/S均值变化更接近Haiku，medium则逐例相关与R/S重复稳定性较好，不能宣布medium全面胜过low。Qwen前后还改变了provider和温度，不能作thinking本身的因果归因。','','Qwen首轮主评分7904、gpt7999；有限补齐后最终Qwen7943、gpt8000。Qwen剩余57项全是response-level六维S请求，五次共285个HTTP429，无模型输出；它们是部署可用性限制，不能称作模型语义评分错误。Qwen R1000、D6000全部完成，S943/1000；gpt R1000/S1000/D6000全部完成。Qwen重复798/800、gpt800/800；Qwen少2项是对应主评分受429影响，未对无主评分对照的项目追加复测。','','Haiku原有5例S缺失保持缺失，没有增加Haiku调用。最大有效Haiku/GPT S面板为495例；三Judge共同S面板仅462例。下面共同面板用相同样本比较，后面的每Judge表保留各自最大四方共同样本，避免混淆。','','## 三Judge严格共同样本：175减Base','','|指标|共同n|Haiku|Qwen thinking|gpt-oss medium|','|---|---:|---:|---:|---:|']
 for label,z in d.get('all_judge_common_panel',{}).items():
  lines.append('|'+label+'|'+str(z['n'])+'|'+'|'.join(f(z['judges'][name]['H_minus_Q']) for name in ['haiku','qwen32_thinking','gptoss120_medium'])+'|')
 lines+=['','S共同面板462例上Haiku改善约0.02058；原495有效例的Haiku改善仍为0.01637。样本范围不同，不是旧分数被修改。','','## 与上一轮gpt-oss low的实际比较','','|指标|low|medium|','|---|---:|---:|']
 previous=ROOT/'artifacts/open-judge-calibration-summary.json'
 if previous.exists():
  old=json.loads(previous.read_text());a=old['models']['gptoss120'];b=d['models']['gptoss120_medium']
  for label in ['R','S_mean','D_mean']:
   lines.append('|175−Base '+label+'|'+f(a['metrics'][label]['endpoint_effect']['open_H_minus_Q'])+'|'+f(b['metrics'][label]['endpoint_effect']['open_H_minus_Q'])+'|')
  lines.append('|逐例Spearman中位数|'+f(a['median_within_policy_metric_spearman'])+'|'+f(b['median_within_policy_metric_spearman'])+'|')
  for label in ['R','S_mean','D_mean']:lines.append('|重复MAE '+label+'|'+f(a['repeats'][label]['mae'])+'|'+f(b['repeats'][label]['mae'])+'|')
  lines.append('|含800重复的确认API美元|'+f(old['billing']['gptoss120']['actual_api_usd'])+'|'+f(d['billing']['gptoss120_medium']['actual_api_usd'])+'|')
 lines+=['','## 当前配置的变化本身：聚类区间','','|Judge/指标|配对n|175−Base|用户95%区间|帖子95%区间|','|---|---:|---:|---|---|']
 for name,x in d['models'].items():
  for label in ['R','S_mean','D_mean','S_communication','D_communication']:
   e=x['metrics'][label]['endpoint_effect'];lines.append('|'+name+'/'+label+'|'+str(e['common_four_way_n'])+'|'+f(e['open_H_minus_Q'])+'|'+interval(e.get('open_delta_user95'))+'|'+interval(e.get('open_delta_post95'))+'|')
 lines+=['','communication的S升/D降在gpt medium下保留，名义用户/帖子区间均不跨0；Qwen均值方向也一致，但其D的用户区间跨0。整体D的改善/下降方向与belief/value结论对Judge敏感，不能把Haiku趋势当成已被所有测量复现，也不能仅凭此认定哪款Judge更接近人类真值。长度分层仅作观察性诊断。','']
 for name,x in d['models'].items():
  lines+=['## '+NAMES.get(name,name),'','### R、S、D均值与Base→175变化','', '|指标|共同n|Haiku Base|Haiku175|本Judge Base|本Judge175|Haiku变化|本Judge变化|变化差|用户95%差区间|帖子95%差区间|','|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|']
  for label in ['R','S_mean','D_mean']:
   e=x['metrics'][label]['endpoint_effect'];values=[label,e['common_four_way_n'],e['haiku_Q_mean'],e['haiku_H_mean'],e['open_Q_mean'],e['open_H_mean'],e['haiku_H_minus_Q'],e['open_H_minus_Q'],e['difference_in_effect']]
   lines.append('|'+ '|'.join(f(z) for z in values)+'|'+interval(e['user95'])+'|'+interval(e['post95'])+'|')
  for prefix in ['S','D']:
   lines+=['','### 六维'+prefix+'变化','', '|维度|共同n|Haiku Base→175|本Judge Base→175|变化差|用户95%差区间|帖子95%差区间|','|---|---:|---:|---:|---:|---|---|']
   for state in STATES:
    e=x['metrics'][prefix+'_'+state]['endpoint_effect'];lines.append('|'+state+'|'+str(e['common_four_way_n'])+'|'+f(e['haiku_H_minus_Q'])+'|'+f(e['open_H_minus_Q'])+'|'+f(e['difference_in_effect'])+'|'+interval(e['user95'])+'|'+interval(e['post95'])+'|')
  lines+=['','### 逐例误差、排序及重复稳定性','', '|指标|Base n/ρ/MAE/bias|175 n/ρ/MAE/bias|重复n/MAE/有符号差|','|---|---|---|---|']
  for label,m in x['metrics'].items():
   cells=[]
   for policy in ['Q','H']:
    a=m['policies'][policy];cells.append('/'.join(f(a.get(k)) for k in ['n','spearman','mae','bias']))
   z=x['repeats'].get(label,{});cells.append('/'.join(f(z.get(k)) for k in ['n','mae','mean_signed_difference']))
   lines.append('|'+label+'|'+'|'.join(cells)+'|')
  lines+=['','ρ为同政策逐例Spearman；bias=本Judge−Haiku。重复MAE基于相同50例两政策的重复，不能与未做同量重复的Haiku直接比较稳定性。','',
   '### 长度分层：本Judge−Haiku分数偏移','', '|指标/政策|≤15词 n/偏移|16–50|51–100|>100|log长度与评分偏差相关ρ|','|---|---|---|---|---|---|']
  for label in ['R','S_communication','D_communication','D_belief','D_value']:
   for policy,z in x['length_diagnostics'].get(label,{}).items():
    cells=[]
    for binname in ['0_15','16_50','51_100','101_100000']:
     a=z['word_bins'][binname];cells.append(str(a['n'])+'/'+f(a['open_minus_haiku']))
    rho=z['log_length_vs_score_residual'].get('spearman');lines.append('|'+label+'/'+policy+'|'+'|'.join(cells)+'|'+f(rho)+'|')
  lines+=['','长度分层是观察关联，不是长度导致评分变化的因果证据。','', '### S与D及回复指标的对应关系','', '|指标对|Base Haikuρ/本Judgeρ/n|175 Haikuρ/本Judgeρ/n|变化Haikuρ/本Judgeρ/n|','|---|---|---|---|']
  for pair,z in x['rq1_associations'].items():
   cells=[]
   for k in ['Q','H','changes']:
    a=z[k];cells.append('/'.join([f(a['haiku'].get('spearman')),f(a['open'].get('spearman')),f(a['open'].get('n'))]))
   lines.append('|'+pair+'|'+'|'.join(cells)+'|')
  lines+=['','### 调用与错误记录','', '```json',json.dumps(d['billing'][name],ensure_ascii=False,indent=2),'```','']
 audit=d.get('request_audit',{})
 lines+=['## 协议审计与解释边界','', '```json',json.dumps(audit,ensure_ascii=False,indent=2),'```','',
 '区间为用户/帖子聚类bootstrap的名义95%区间，多个维度为探索性诊断，不宣称已经完成多重比较确认。自动等效筛选标记仅是诊断，不作为采用开放Judge的强制门槛。','',
 '端点评测与训练reward的四候选联合评分不同；本轮不能直接证明训练优势方向或reward抗hacking。最终选型需结合速度、费用、六维偏移及后续P0四候选组的表现；本报告不自动切换训练配置。','']
 config=json.loads((ROOT/'research/stages/open-judge-thinking-20261201.authorized.json').read_text())['judge_configurations']
 lines+=['## 实际冻结的配置与复用入口','','工作目录：`/home/ruich/workspace/repos/cs329h-research`。只读结果：`.venv-local/bin/python scripts/calibrate_open_judges.py result --stage thinking`；报告生成：`.venv-local/bin/python scripts/report_thinking_judges.py`。该stage付费授权已关闭，防止误重启。','','```json',json.dumps(config,ensure_ascii=False,indent=2),'```','']
 out=ROOT/'docs/THINKING_JUDGE_RESULTS_20261201_ZH.md';out.write_text('\n'.join(lines).rstrip()+'\n');print(str(out))
if __name__=='__main__':main()
