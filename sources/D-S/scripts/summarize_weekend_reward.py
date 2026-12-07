"""Rebuild reward comparison from cached Pod records. No network/model/Judge calls."""
import json,pathlib,collections,time,statistics
ROOT=pathlib.Path('/workspace/humanlm-cache/research')
OUT=ROOT/'jcn-20261203/analysis/reward-behavior'
RUN=ROOT/'runs/research-jfix276-cerebras-20261203-r1'
def read(p): return json.loads(p.read_text())
def rows(p):
 out=[]
 for line in p.read_text().splitlines():
  try: out.append(json.loads(line))
  except json.JSONDecodeError: pass
 return out
def save(p,x): p.write_text(json.dumps(x,indent=2,ensure_ascii=False))
inv=read(RUN/'active_invocation.json')
resume=int(pathlib.Path(inv['resume']).name.rsplit('_',1)[-1]) if inv.get('resume') else 0
current={int(x['global_step']):x for x in rows(RUN/'train_metrics.jsonl') if not resume or int(x['global_step'])<=resume or x['unix_time']>=inv['started_unix']}
old={int(x.get('training/global_step',x.get('_step',0))):x for x in rows(OUT/'old_wandb_full_history.jsonl') if isinstance(x.get('actor/pg_loss'),(int,float))}
matched=set(old)&set(current)
task={(int(x['global_step']),x['task']):x for x in rows(RUN/'task_metrics.jsonl') if int(x['global_step']) in matched}
phases=[(1,25),(26,75),(76,125),(126,175),(176,225),(226,276)]
tasks=['response','communication','stance','emotion','belief','value','goal']
table=[]
for lo,hi in phases:
 for t in tasks:
  pairs=[(old[s],v) for (s,k),v in task.items() if k==t and lo<=s<=hi and old[s].get('task/'+t+'/groups',0)>0]
  if not pairs:continue
  x={'range':[lo,hi],'task':t,'matched_steps':len(pairs)}
  for name,index in [('closed',0),('current',1)]:
   def get(v,k): return v.get('task/'+t+'/'+k) if index==0 else v.get(k)
   vv=[p[index] for p in pairs]; n=sum(get(v,'groups') for v in vv)
   x[name]={'groups':n}
   for metric in ['zero_variance_group_rate','mean_group_range','zero_reward_rate','effective_reward_mean','output_tokens_mean','positive_advantage_rate']:
    weight='rollouts' if metric in ['zero_reward_rate','effective_reward_mean','output_tokens_mean','positive_advantage_rate'] else 'groups'
    valid=[v for v in vv if isinstance(get(v,metric),(int,float))]
    den=sum(get(v,weight) or 0 for v in valid)
    x[name][metric]=sum(get(v,metric)*(get(v,weight) or 0) for v in valid)/den if den else None
   x[name]['tie_rate']=x[name]['zero_variance_group_rate']
   x[name]['active_reward_groups']=n*(1-x[name]['tie_rate'])
  table.append(x)
save(OUT/'matched_task_group_signal.json',table)
duplicate=read(OUT/'current_duplicate_vs_judge_ties.json')
consistency=read(OUT/'raw_to_native_group_signal_consistency.json')
diag=read(OUT/'original-judge-controlled32/summary.json')
diagrows=rows(OUT/'original-judge-controlled32/judge_metrics.jsonl')
diagcost=sum(x.get('actual_usd',0) or 0 for x in diagrows)
detail=rows(OUT/'current_unique_candidate_groups.jsonl')
base=read(OUT/'results.json')
base['limits']=[s for s in base['limits'] if 'tie fractions' not in s]
base['limits'].append('Old task-level tie fractions and group ranges are available in full cached W&B history; old individual candidate score arrays remain unavailable.')
base['matched_task_group_signal']=table
base['same_candidate_original_judge_diagnostic']=diag
save(OUT/'results.json',base)
# No paid diagnostic is reissued when this report is regenerated.
result={'created_unix':time.time(),'latest_current_step':max(current),'matched_training_steps':len(matched),
 'old_run':'opinion-joint-276-runpod-20261128','same_candidate_diagnostic':diag,
 'diagnostic_actual_api_usd':diagcost,'diagnostic_requests':len(diagrows),
 'matched_task_group_signal':table,'duplicate_vs_tie':duplicate,
 'raw_native_consistency':consistency,'new_model_calls':0,'new_Judge_calls':0,
 'raw_audit_is_cached_snapshot':True}
save(OUT/'detailed_comparison.json',result)
lines=['# 上周与本轮训练 reward 行为详细比较','','本报告由缓存日志免费重建；不会重复32组付费诊断。原始数据、候选和分析均保存在Pod。','',
 '## 当前判断','',
 '本轮存在真实的组内评分区分度下降。它是值得关注的训练信号差异，但尚未证明其单独造成R增长偏弱。模型、解码schema、训练轨迹、身份映射修复、卡数等因素没有被一次性隔离。',
 '旧训练Judge是GPT-5-mini medium，旧固定面板Judge为Haiku；本轮训练是gpt-oss-120b medium/Cerebras，固定面板原通道为Crusoe。不能把不同Judge的绝对reward或评测分数直接相减。','',
 '## 同步数、同任务的组内信号','',
 '仅使用两轮均有记录的训练步；组数加权，保留恢复后有效尾段。任务组数相同不保证候选文本相同。','',
 '|步数|任务|旧/新组数|旧同分组率|新同分组率|旧/新非同分组数|',
 '|---|---|---:|---:|---:|---:|']
for x in table:
 a,b=x['closed'],x['current']
 lines.append(f"|{x['range'][0]}–{x['range'][1]}|{x['task']}|{a['groups']}/{b['groups']}|{a['tie_rate']:.1%}|{b['tie_rate']:.1%}|{a['active_reward_groups']:.0f}/{b['active_reward_groups']:.0f}|")
lines+=['','组内四候选同分时，标准化后的任务reward advantage为0；KL项仍可产生梯度。单纯平均reward或极差降低并不能推出梯度变弱，因为GRPO使用组内标准差归一化。','',
 '## 是否只是四候选完全相同','',
 '|步数|response组数|仅一种候选文本的组数|文本不同却同分的组数|',
 '|---|---:|---:|---:|']
for x in duplicate:
 if x['task']=='response':
  lines.append(f"|{x['steps']}|{x['judged_groups']}|{x['single_distinct_candidate_groups']}|{x['tied_despite_distinct_candidates']}|")
lines+=['','126–175步，229个response组均包含不同候选，145组仍同分。该阶段的高同分率不能主要由四条完全重复的候选解释。原始输出按提交step时间归档，不是候选UID级别的完整证明。','',
 '## 同一批候选：旧Judge设置对照','',
 f"32组全部成功；复用当前gpt-oss原始分数，仅按上周原设置补GPT-5-mini评分，实际API记录费用US$ {diagcost:.6f}，不含Pod租赁。",
 f"- gpt-oss同分的16组，旧Judge能区分其中{diag['original_judge_distinguishes_gptoss_tied']}组。",
 f"- gpt-oss非同分的16组，旧Judge将其中{diag['original_judge_ties_gptoss_ranked']}组打成同分。",
 f"- {diag['groups_with_opposite_nonzero_advantage_signs']}组至少一个候选出现相反的非零advantage正负号。",
 f"- 候选advantage正负号平均一致率{diag['mean_advantage_sign_agreement']:.1%}，含零号。",
 '按早期/后期与同分/非同分各抽8组，属于有针对性的诊断，不能估计自然总体分歧率。旧无schema、新strict schema；这是两套实际Judge方案的对照，不能隔离模型权重与schema的各自影响。没有更新任何训练参数或配置。','',
 '## 解析到训练聚合的复核边界','',
 f"缓存审计覆盖{consistency['covered_task_batches']}个task-batch／{consistency['covered_groups']}组；其中{len(consistency['mismatched_batches'])}个batch的原始Judge组极差或同分率与原生记录未完全对应。",
 '这33项尚需核对格式后处理、raw到step映射、重试/去重与候选覆盖；不能据此宣称全部是实现错误，也不能宣称pipeline已完全排除问题。晚期response的高同分率已直接出现在原始Judge返回中。','',
 '## 长度与reward','',
 '|阶段|任务|长者胜/负/平|非平局中长者胜率|',
 '|---|---|---:|---:|']
for x in base['current_unique_candidate_length_reward_pairs']:
 if x['task'] in ['communication','response']:
  r=x['longer_win_rate_among_non_ties']
  lines.append(f"|{x['phase']}|{x['task']}|{x['longer_wins']}/{x['longer_loses']}/{x['tied']}|{r:.1%}|" if r is not None else f"|{x['phase']}|{x['task']}|0/0/{x['tied']}|NA|")
lines+=['','长度统计使用去重候选，语义内容混杂，不能据此估算长度的因果奖励。当前审计快照和后续训练新增记录的截止不同，需注明样本范围。','',
 '## 与固定面板结果共同解读','',
 '175步原Crusoe通道完整500例：R .17008→.197064，S .2536533→.327152，D .1976287→.222102。R/S/D相对本轮初始值的主要用户聚类95%区间均高于0。',
 'communication：S +.110288，95%区间[.079147,.141841]；D -.046800，区间[-.084521,-.010777]。单seed、名义区间、固定validation，不等于已复现作者最终结果。',
 '因此不能判断新Judge完全不可用，也不能以总体增益掩盖communication D下降。继续现有授权训练及225/276与C150评测；本分析不会自行切换Judge或启动新训练。','',
 '## 重建入口','',
 '在Pod运行：/workspace/humanlm-env/bin/python /workspace/jcn-control/summarize-weekend-reward.py。',
 '依赖：旧W&B完整缓存、当前train/task日志、既有raw审计JSON和original-judge-controlled32缓存。入口不联网、不做模型或Judge调用。完整候选原文与两套打分保存在controlled32的group文件及judge_raw中。','']
(OUT/'DETAILED_REPORT_ZH.md').write_text('\n'.join(lines))
p=OUT/'REPORT_ZH.md'
t=p.read_text()
t=t.replace('旧组内原始候选评分尚未找到，不能由batch平均值推算旧排序/平分率；这部分明确缺证据。','旧单候选评分尚未找到；但完整W&B已找到任务级同分率与组极差，可直接比较，详见DETAILED_REPORT_ZH.md。')
p.write_text(t if 'DETAILED_REPORT_ZH.md' in t[:250] else '最新详细对照见 [DETAILED_REPORT_ZH.md](DETAILED_REPORT_ZH.md)。\n\n'+t)
print(json.dumps({'report':str(OUT/'DETAILED_REPORT_ZH.md'),'last_step':max(current),'same_group_diagnostic':diag,'diagnostic_actual_api_usd':diagcost},ensure_ascii=True))

# Cache linked raw-rationale cases for interpretation; no scoring calls.
import hashlib
controlled=OUT/'original-judge-controlled32'
oldraw={hashlib.sha256(x['prompt'].encode()).hexdigest():x for x in (read(p) for p in (controlled/'judge_raw').glob('*.json'))}
cases=[]
for p in sorted(controlled.glob('group-*.json')):
 g=read(p)
 if g.get('status')!='ok':continue
 if not ((g['step']>=126 and g['zero_variance'] and not g['original_zero_variance']) or g.get('opposite_nonzero_advantage_signs',0)>0):continue
 a=read(pathlib.Path(g['raw_path']));b=oldraw.get(g['prompt_sha256'])
 if not b:continue
 cases.append({**g,'current_raw_content':a['response']['choices'][0]['message']['content'],'old_raw_content':b['response']['choices'][0]['message']['content']})
save(OUT/'same_candidate_rationale_cases.json',cases)
gapfile=OUT/'native_empty_zero_gap_check.json'
gap=read(gapfile) if gapfile.exists() else None
extra=['','## 聚合差异的进一步核实','']
if gap:
 extra += [f"33个不一致batch中，{gap['compatible_batches']}个均在数值上与原生空字段补零机制相容：官方路径在Judge之前过滤空字段，随后把相应候选的0分补回；单看Judge返回会遗漏这些0。去重同样会减少候选数，因此这不是逐UID确认，也不把33项宣称为已证明的实现错误。"]
extra += ['','## 同候选分歧案例','',
 'step128一组已有response候选为20/30/33/20词；本轮四分均0，旧Judge为.80/.88/.70/.73。两者提取的参考关键点都围绕mother作为称谓与实际养育行为，但当前Judge要求更字面的名词/动词表达，并对额外攻击性措辞施加约.5罚分，旧Judge接受行为层面的语义转述并给较小罚分。该案例说明同rubric仍可能产生不同的语义匹配与扣分行为；不能仅凭旧Judge更高就断言其更正确。',
 '原始thought、两套评分与prompt哈希见same_candidate_rationale_cases.json；这是定性案例，不是独立人工正确性标注。']
with (OUT/'DETAILED_REPORT_ZH.md').open('a') as f:f.write('\n'.join(extra)+'\n')

# C/N training-signal diagnostics: do not replace fixed-panel before/after evaluation.
cn=[]
for label,runs in [('C',['rq2-c-ossm-v1','rq2-c-ossm-cont150-v1']),('N',['rq2-n-ossm-v1'])]:
 retained={}
 for rid in runs:
  rr=ROOT/'runs'/rid;iv=read(rr/'active_invocation.json')
  rs=int(pathlib.Path(iv['resume']).name.rsplit('_',1)[-1]) if iv.get('resume') else 0
  committed={int(v['global_step']) for v in rows(rr/'train_metrics.jsonl') if not rs or int(v['global_step'])<=rs or v['unix_time']>=iv['started_unix']}
  for v in rows(rr/'task_metrics.jsonl'):
   if v['global_step'] in committed:retained[v['global_step'],v['task']]=v
 for lo,hi in [(1,25),(26,50),(51,75),(76,100),(101,125),(126,150)]:
  vv=[v for (step,task),v in retained.items() if task=='response' and lo<=step<=hi]
  if not vv:continue
  z={'run':label,'steps':[min(v['global_step'] for v in vv),max(v['global_step'] for v in vv)],'groups':sum(v['groups'] for v in vv)}
  for k,w in [('zero_variance_group_rate','groups'),('effective_reward_mean','rollouts'),('output_tokens_mean','rollouts'),('positive_advantage_rate','rollouts')]:
   z[k]=sum(v[k]*v[w] for v in vv)/sum(v[w] for v in vv)
  cn.append(z)
save(OUT/'current_CN_signal.json',cn)
extra=['','## C/N目前的训练信号（不代替固定面板验收）','','|run|已观察步段|组数|同分组率|正advantage rollout比例|平均输出tokens|','|---|---|---:|---:|---:|---:|']
for z in cn:extra.append(f"|{z['run']}|{z['steps']}|{z['groups']}|{z['zero_variance_group_rate']:.1%}|{z['positive_advantage_rate']:.1%}|{z['output_tokens_mean']:.1f}|")
extra+=['','阶段平均仅用于描述训练信号分布，不是训练前后效果比较。效果仍以同一固定500例R/S评测、配对置信区间及C50/N50对照判断。后续延长C与50步N不构成等预算训练对照。']
with (OUT/'DETAILED_REPORT_ZH.md').open('a') as f:f.write('\n'.join(extra)+'\n')

# Decompose ties already present in the successful raw JSON; no failure-to-zero inference.
raw_groups=rows(OUT/'current_unique_candidate_groups.jsonl')
tie_detail=[]
for task_name in ['response','communication']:
 for lo,hi in [(1,25),(26,75),(76,125),(126,175),(176,225)]:
  gg=[g for g in raw_groups if g['task']==task_name and lo<=g['step']<=hi]
  tt=[g for g in gg if g['zero_variance']]
  tie_detail.append({'task':task_name,'steps':[lo,hi],'raw_groups':len(gg),'ties':len(tt),'all_zero_ties':sum(max(g['scores'])==0 for g in tt),'positive_ties':sum(max(g['scores'])>0 for g in tt)})
diag_groups=[read(p) for p in controlled.glob('group-*.json') if read(p).get('status')=='ok']
score_detail={}
for name,key in [('current','scores'),('old','original_judge_scores')]:
 flat=[v for g in diag_groups for v in g[key]]
 score_detail[name]={'candidate_count':len(flat),'explicit_zero_scores':sum(v==0 for v in flat),'mean_distinct_scores_per_group':statistics.mean(len(set(g[key])) for g in diag_groups)}
save(OUT/'tie_decomposition.json',{'raw':tie_detail,'targeted32':score_detail,'limits':'Cached raw groups are a snapshot; targeted32 is not a population sample. Diagnostic includes response groups only, not six state group rejudging.','new_Judge_calls':0})
extra=['','## 同分是否主要来自显式0分','',
 '126–175步的原始response Judge返回中，145个同分组有103个是显式全0、42个为相同正分。该部分的0存在于成功返回的原始JSON，不是由网络错误自动填0得到。',
 '32组控制诊断仅包含response：128个候选中，新Judge显式0分64个，旧Judge21个；每组不同分值数平均1.78与2.72。因刻意分层抽样，不推广为总体比例，也未完成六种state的同候选旧Judge复评。',
 '因此“同分增加”包含零分饱和及正分同分两部分。它提供可追踪的训练信号差异，但没有独立人工正确性标签，不能据此宣布旧Judge必然更准确。']
with (OUT/'DETAILED_REPORT_ZH.md').open('a') as f:f.write('\n'.join(extra)+'\n')
