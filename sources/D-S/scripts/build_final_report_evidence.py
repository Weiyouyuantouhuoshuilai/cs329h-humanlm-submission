"""Recollect already-completed HumanLM analyses into report material; no network/LLM/GPU.

Inputs are small existing aggregate receipts, not datasets or raw generations.
No new confidence intervals or model results are estimated here.
"""
import argparse
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
STATES=['stance','emotion','belief','value','goal','communication']


def table(headers, rows):
    return '\n'.join(['|'+'|'.join(headers)+'|','|'+'|'.join(['---']*len(headers))+'|',
                      *['|'+'|'.join(map(str,row))+'|' for row in rows]])+'\n'


def f(value, signed=False):
    return '—' if value is None else format(value,'+.5f' if signed else '.5f')


def ci(values):
    return '['+', '.join(f(v,signed=True) for v in values)+']'


def build(historical, audit_root, output, evidence_json):
    sources=[]
    def source(label,path):
        path=Path(path);raw=path.read_bytes()
        sources.append({'id':label,'path':str(path.resolve()),'bytes':len(raw),
                        'sha256':hashlib.sha256(raw).hexdigest()})
        return json.loads(raw)
    old=source('E01',Path(historical)/'rq1_through400_results.json')
    pub=source('E02',ROOT/'artifacts/rq1-public-qh-v500-summary.json')
    oss=source('E03',ROOT/'artifacts/open-judge-calibration-summary.json')
    thinking=source('E04',ROOT/'artifacts/open-judge-thinking-summary.json')
    test=source('E05',Path(audit_root)/'artifacts/recap/TEST_SUMMARY_ARCHIVE_CHECK.json')
    length=source('E06',Path(audit_root)/'artifacts/judge-drift-audit/OFFICIAL_COMPARISON.json')
    drift=source('E07',Path(audit_root)/'artifacts/judge-drift-audit/BLINDED_KEYPOINT_REVIEW.json')
    penalty=source('E08',ROOT/'artifacts/offline_penalty_archive_summary.json')
    gradient=source('E09',Path(audit_root)/'artifacts/state-gradient-audit/GRADIENT_COUNTERFACTUAL_CPU.json')
    training_cost=source('E10',Path(audit_root)/'artifacts/handoff/PARENT276_COST_RECONSTRUCTION.json')
    q235=source('E11',ROOT/'artifacts/open-judge-qwen235-stop-budget.json')
    paper=source('E12',Path(audit_root)/'artifacts/paper-source-verification/LIVE_PAPER_PROVENANCE_AND_LENGTH_SEARCH.json')
    q235_progress=source('E13',ROOT/'artifacts/open-judge-qwen235-observed.json')
    baseline=source('E14',ROOT/'artifacts/A-frozen-baseline-summary.json')
    assert old['sample_count']==pub['sample_count']==oss['sample_count']==thinking['sample_count']==500
    assert set(old['steps'])=={0,25,75,125,175,200,225,276,300,350,400}
    assert test['summary']['checkpoint_step']==175 and test['summary']['sample_count']==3364
    assert not oss['request_audit']['mismatches'] and not thinking['request_audit']['mismatches']
    assert old['input_audit']['native_score_parse_mismatches']==0
    pm=pub['metrics'];lookup={(row['step'],row['metric']):row for row in old['trajectory']}
    judges=[('Haiku4.5',None),('Qwen32 non-thinking',oss['models']['qwen32']),
            ('gpt-oss120 low',oss['models']['gptoss120']),('Qwen32 thinking',thinking['models']['qwen32_thinking']),
            ('gpt-oss120 medium',thinking['models']['gptoss120_medium'])]
    blocks=[]
    def add(text):blocks.append(text.strip()+'\n')
    add("""# HumanLM final report证据汇总：2026-11-28至2026-12-02

本材料重新收集已完成分析，不是新实验结果或最终论文。工作目录`/home/ruich/workspace/repos/cs329h-research`。生成过程只读已有小型统计/审计文件，不调用模型、Judge、GPU或Pod，不改变训练/评测配置，不重新计算显著性。本地只新增代码、文档与小型数值汇总；原始生成、数据和权重不迁回本地。

## 0. 先固定三项测量和三组证据

|符号|评价对象|解释|
|---|---|---|
|R|最终response|与观察到的人类回复的overall alignment；主要系统指标|
|S_d|同一最终response|其中体现的某维state alignment；六维联合评分|
|D_d|单独提示生成的state描述|与人类回复所支持状态的consistency；额外RQ1诊断|

旧11月29日报告把D写成C。本材料统一写D，避免与RQ2实验C混淆。D不是心理状态真值准确率。S/D虽同在0–1，任务、候选和rubric不同，绝对分差不构成state利用效率。训练batch reward也不是固定面板D。

1. **旧自训run**：真实训练276步并延续到403；固定面板最后测到400。存在已确认身份兼容缺陷和有效生成预算语义差异，因此是可追溯的复现尝试/探索轨迹，不是干净的严格官方复现。
2. **公开Q/H重新评测**：公开Qwen3-8B与作者Opinion175，在身份修复后的独立协议上，同一历史500例R/S/D；不能拼到旧曲线中。
3. **开放Judge重评**：复用第2组全部模型输出，改变Judge。没有重生成政策模型文本；没有重评第1组全部0–400节点。

所有500例面板涉及384名用户、20个帖子。跨用户聚类区间条件于该面板和单次生成/Judge；不包括独立训练seed的不确定性。S/D汇总为逐例六维等权平均后求均值，仅纳入六维完整样本。所有配对差仅用共同有效ID，缺失不补零。

时间线：11/28–29旧训练与0–400分析；11/29身份/分支/rubric/梯度/冗长审计及归档；11/30公开Q/H前100→完整500；12/01开放Judge与thinking/重复校准；12/02材料汇总及本地pipeline准备。不得把预备代码当成已完成的RQ2/RQ3结果。""")
    add("""## 1. 我们自己的训练：实际设置与整体轨迹

主run为`opinion-joint-276-runpod-20261128`，8×A100 SXM80GB，同节点FSDP，rollout TP1。固定Qwen3-8B初始化及KL reference，公开recipe `6a7dbd3f143fc0a9af599ed7a458fc503341f846`，VERL `32705dc135c9a4a06f359361b3d394610ad07e0c`，项目兼容overlay。

七任务混合共享policy；global batch32、group4（128轨迹/step）、global mini16轨迹、每step8次optimizer update；GRPO、LR1e-6、constant、warmup0，KL low_var_kl×0.001。训练GPT-5-mini；评测Haiku4.5。六state thinking关闭，response开启。主run从base开始，2步保存后同run显式恢复；276步对应8832个任务输入、35328条rollout、2208次optimizer update。随后从完整276状态恢复，另设550步continuation horizon；用户要求停止于403，400是最后已评估节点。旧276与延长阶段的目标上限不同，不能混称原定400步训练。

重要命名：276是作者披露的run长度，不是当前公开数据的一整个epoch。当前50%子集18,895行×7任务=132,265项，batch32/drop_last下约4133 batches/epoch；作者历史manifest与276的精确对应仍未知。不能为补epoch擅自扩成4133步。

以下为旧协议逐节点均值；不是跨节点固定完整样本的配对差。[E01]""")
    add(table(['step','R','S均值','D均值','S完整n','D完整n'],[
        [step,f(lookup[step,'R']['mean']),f(lookup[step,'S_mean']['mean']),f(lookup[step,'C_mean']['mean']),
         lookup[step,'S_mean']['n'],lookup[step,'C_mean']['n']] for step in old['steps']]))
    add("""R的观察峰值在125步，200/225亦约0.23；后期没有持续收益。S大体上升，D在25步短升后长期下降。不能事后宣布125是独立验证的最优训练长度，也不能把每次相邻均值下降视作显著退化。

### 1.1 主要配对统计

以下直接引用原5000次用户cluster bootstrap及帖子敏感性结果，没有重新选择检验。[E01]""")
    wanted=[(125,0,'R'),(400,0,'R'),(400,0,'S_mean'),(400,0,'C_mean'),(400,276,'R'),(400,276,'C_mean'),(400,350,'R'),(400,350,'C_mean')]
    rows=[]
    for late,early,metric in wanted:
        items=[x for x in old['contrasts'] if (x['late'],x['early'],x['metric'])==(late,early,metric)]
        if not items:continue
        x=items[0];rows.append([f'{late}−{early}',metric.replace('C_','D_'),x['n'],f(x['mean_difference'],True),ci(x['user_ci95']),ci(x['post_ci95'])])
    add(table(['比较','指标','配对n','差值','用户95%','帖子95%'],rows))
    add("""125−Base的R改善有较明确证据；400−Base的R用户区间跨0。400相对125的名义R区间虽为负，但125是事后峰值，Holm敏感性检查后不能作稳健选点结论。400−Base的D下降约0.141很大；六维D均通过旧报告12维BH-FDR主分析。S的belief/value/goal改善较清楚，emotion对聚类方式敏感，stance未通过FDR，communication近乎持平。

### 1.2 六维S完整轨迹

每格为该节点可用样本均值；S是同条response的六维联合评分。[E01]""")
    add(table(['step',*STATES],[[step,*[f(lookup[step,'S_'+d]['mean']) for d in STATES]] for step in old['steps']]))
    add('''### 1.3 六维D完整轨迹

旧字段C统一改写为D。350步goal和400步stance各缺一项，因此完整六维均值与各维可用均值再平均在末位可能不同。[E01]''')
    add(table(['step',*STATES],[[step,*[f(lookup[step,'C_'+d]['mean']) for d in STATES]] for step in old['steps']]))
    add("""### 1.4 关联必须区分三个层级

- 11个checkpoint均值的R–D描述性相关约−0.647；节点非独立，不能当成能力交换的因果证据。
- 固定400步，逐样本R–D约+0.685，R–S约+0.632，S–D约+0.605。
- 同一样本Base→400的ΔR–ΔD约+0.145，ΔR–ΔS约+0.338。499例中，176例R升D降、171例二者均降、29例二者均升、14例R降D升，其余至少一项持平。

容易样本可同时有较高R/S/D，而训练均值仍走向不同；二者不矛盾。共享reference/Judge及样本难度也可能贡献相关。没有做因果中介分解。[E01]""")
    add('''## 2. 冗长、越界与reward：哪些机制已证实

### 2.1 固定面板输出行为

下表仅独立state输出，不是最终response长度。[E01]''')
    add(table(['step','平均词数','中位词数','>15词','严格标签有效','空输出','length结束/3000'],[
        [x['step'],format(x['mean_words'],'.2f'),format(x['median_words'],'.1f'),format(x['over15_rate']*100,'.2f')+'%',
         format(x['strict_format_rate']*100,'.2f')+'%',x['empty'],x['length_finish_count']] for x in old['style']]))
    add("""400步格式有效率99.97%，无空输出、无长度上限结束；一个D标量缺失无法解释0.286→0.145的下降。旧own175全部3000份state在目标闭合标签停止，最大562生成token，低于1024；因此评测端停止失效不是已有证据支持的四倍解释。

### 2.2 我们175 vs 作者175：同一旧生成对照

这是11/29 generation-only对照，与11/30重评的数值不混合。两边均3000份直接state；整体108.1347 vs28.5380词，约3.79倍。[E06]""")
    add(table(['state','作者175词数','我们175词数','倍数','作者回复式开头代理','我们代理'],[
        [x['task'],format(x['official175_mean_words'],'.2f'),format(x['own175_mean_words'],'.2f'),format(x['own_official_ratio'],'.2f')+'×',
         format(x['official_reply_prefix_rate']*100,'.1f')+'%',format(x['own_reply_prefix_rate']*100,'.1f')+'%'] for x in length['rows']]))
    add("""最大倍数是goal，不是communication。回复式开头正则代理整体在官方模型反而更高（46.43% vs24.60%）；它不是人工任务遵循标签，不能解释我们整体更长。部分长state是跨维解释性扩写，而非直接给用户回话。

最终response另计：完整标签子集官方175约46.21词（n497），own175约88.85词（n467）；thinking约313.23 vs414.28词；总生成token均值479.36 vs671.95，length结束3/500 vs33/500。子集不同，不能当严格配对效应，亦不是四倍。[Handoff §5.4]

### 2.3 局部奖励失焦的可复核个案

同一communication训练组：13词沟通风格描述得0；303词直接回复得0.75。另一个个案9词描述0.067、51词回复0.783。prompt中有正确communication描述；Judge却主要按NTA立场、责任归属及行动建议等内容提取keypoints，用内容覆盖压过了风格任务。原生提取器也接受同样分数，不能归结为适配器把0改为0.75。

第一组真实reward为[0.33,0.38,0,0.75]。原生GRPO下13词候选advantage约−1.18860，policy loss对其logprob导数约+0.29715；303词候选advantage约+1.25373，导数约−0.31343。直接policy项会压低前者、提高后者的概率；共享模型总更新不保证每条文本最终概率必然沿该方向变化。

可观察机制是：维度失焦→越界/扩写获得相对奖励→能够进入policy学习。未证明该链条解释了历史Qwen的全部长度增长，更未解释作者同普通公开rubric为何更短。[E09及STATE_REWARD_GRADIENT_AUDIT.md]

### 2.4 六类state的失焦范围与训练分段

96组分层单次助手质性核读：每任务早期1–50步8组、后期176–276步8组。隐藏阶段/step/分数，展示任务/keypoints及候选片段；不是独立人类双盲标注。明显偏移30、混合46、合理20。[E07]""")
    add(table(['state','早期明显偏移/8','后期/8','合计/16','混合/16'],[
        ['stance',0,0,0,9],['emotion',1,2,3,12],['belief',5,7,12,4],['value',2,5,7,8],['goal',0,2,2,8],['communication',3,3,6,5]]))
    add("""这里“明显偏移”包括belief被当value、评价错误人物，以及用回复内容代替目标维度；不等于所有候选都是直接回复，更不是全体reward错误率。明显偏移11/48→19/48的探索性阶段检验约p0.0756，不能确认随训练加重。

全量父run8809请求中，纵向统计守卫解析8805组、34137个去重候选；六state可解析7565组。另一个原生兼容解析回放使用8806组/34140候选，分母不同，不能从差一组推断漏评分。时间阶段由provider时间近似绑定step并用mtime作敏感性，不替代完整UID join。只观察去重候选，不能冒充全部rollout比例。

|state|1–50平均词数|51–100|101–175|176–276|早期最长−最短reward|后期最长−最短reward|
|---|---:|---:|---:|---:|---:|---:|
|stance|25.33|75.05|101.34|138.71|+0.0006|+0.0086|
|emotion|23.75|43.74|91.25|144.38|+0.0146|+0.0134|
|belief|21.21|43.36|94.66|134.12|+0.0439|+0.0079|
|value|22.62|62.55|92.29|144.84|+0.0301|+0.0111|
|goal|17.38|36.50|83.91|110.03|−0.0011|−0.0006|
|communication|13.26|29.89|48.78|132.34|+0.0517|+0.0033|

communication早期129组最长−最短reward差+0.0517，step聚类95%[0.0052,0.0919]；后期479组+0.0033，区间跨0。前50步含≤15词和>15词候选的55组communication，长候选均分高0.06854。内容也不同，不能叫纯长度效应；后期几乎全组已长，缺少短候选反事实，不能用后期差异减弱反证早期放大机制。[JUDGE_DRIFT_LONGITUDINAL_ZH.md]

### 2.5 State reward是否真的参与梯度

隔离CPU执行原生reward manager、GRPO、policy loss和actor.update_policy；小型Embedding+Linear模型、合成tokens、缓存真实分数，7任务×4候选，11种干预。六state分别保留时均有非零梯度/更新；全零及组内平分对照为零。全部reward梯度范数0.26020、只保留state约0.22194、仅response约0.08837；梯度可加性最大误差2.78e−17，早期/后期原生实现结果相同。[E09]

这削弱“state reward整体没接入，所以训练退回response-only GRPO-think”的解释。但历史Qwen/FSDP逐任务梯度与完整batch/logprob未保存，CPU反事实不是实际八卡梯度重放，不能宣布所有端到端问题已排除。276最后29个state组中21组非平分，也支持state reward不只是恒定日志。

### 2.6 Length penalty离线反事实：已做但未重训

已有6942个四个不同且非空候选的state组，communication1117；排除623组无法从去重日志恢复四候选映射的记录。15/30/60词阈值×0.01/0.03/0.05/0.10系数×是否clip0，均重放原分数，无新Judge。[E08]

|communication，30词|原生|λ0.03不裁剪|λ0.03裁剪0|λ0.05裁剪0|
|---|---:|---:|---:|---:|
|平分组比例|32.05%|7.70%|23.01%|24.44%|
|最长候选获正优势比例|38.76%|30.71%|30.53%|27.75%|

只证明组内相对学习信号可改变，未证明新模型会更短或语义更好。GRPO中心化/标准化会抵消组内共同常数，平分组里的小罚项却可能成为全部相对信号；不能用平均罚项小来断言干预弱。不裁剪可能使有效长输出低于原生invalid0分；clip0又增加平分。正式罚项未由这些回放得到实验验证。""")
    add("""## 3. 配置/实现核查：已排除、已确认与未解决

|问题|已经取得的证据|仍不能推出|
|---|---|---|
|S rubric误接到state训练|8809条实际训练prompt与选定公开普通模板逐字匹配；communication1324组分数映射一致|不证明Judge语义判断正确或作者历史override相同|
|state reward没参与学习|原生CPU反事实有非零梯度与更新，平分/零分控制正常|不是历史Qwen/FSDP梯度重放|
|数据身份兼容|3023/18895训练行、35/500 validation、347/3364 test受影响；部分HUMAN标记丢失|过滤35例不能消除受污染训练对全部样本的影响|
|1024预算|V1服务端默认预算与训练保留长度不同；已用原生参数fixture复现|未定量证明导致3.79倍冗长|
|停止/解析|own175 state全在目标闭合标签结束；原生解析回放及4-gram CPU对照通过|不能证明全部GPU执行逐位等价|
|sampler|使用对应官方VERL的stateful RandomSampler，不是自创采样|与早期版本排列不同，但无证据是主因|
|训练分支|使用混合七任务heterogeneous thinking主线，与论文方法及后期recipe相符|作者发布权重原始resolved run未取得|
|stricter|早期有更严格Judge变体，未找到实际启用证据|不能称我们漏开了官方默认开关|

身份问题是具体实现缺陷，已做隔离修复；旧权重不会自动修复。排除35条有缺陷validation后，400−Base的D仍约−0.14454，95%用户[−0.15810,−0.13031]：它只排除“这35例单独拖低均值”，不排除训练缺陷影响。

V1有效预算示例：prompt1000/2048/4519/5120 token时，旧V0上限都1024；所选V1默认预算分别5144/4096/1625/1024，然后仅保留前1024用于训练。历史训练保留序列到1024比例约0.75%–0.96%；多数state远低于上限，不能简单把全部扩写归因为预算。历史pre-slice长度和逐请求sampling trace缺失。新pipeline显式传1024，但尚无修复后新训练结果。

48-token字段仅在非混合增强的层级separate_generation路径读取；所用混合增强路径不消费它。模式名与同名布尔变量不可混淆。为了启用48而切换整个训练分支，会同时改变输入/任务推进；不能称最小官方修复。

### 3.1 官方主线数据流与本项目观测位置

公开Opinion行包含用户persona、帖子/回复上下文和reference response。身份映射负责标记上下文中的目标HUMAN；训练冻结子集经七任务augmentation后由官方sampler取task rows。每个输入生成4个候选；state task使用对应维度state_reward，response task使用response_reward，Judge在同组候选中产生对应标量。scalar reward经原生GRPO组内相对优势进入token policy loss，并加入固定Qwen reference KL。混合任务共享参数，但不是先生成六state再把它们输入response。

固定panel另行推理：response同时测R和其中体现的六维S；六种state分别生成并测D。S和D不是同一批候选的两个名称；独立D输出并未被当前A response消费。训练reward均值、训练loss与固定panel的R/S/D处于不同层级，不能互相代替。

### 3.2 D.10和论文版本

已核对PMLR30页正式版PDF第18页D.10：作者承认latent-state length inflation，并称训练使用length penalty。该段未给单位、阈值、公式、系数或与发布175的启用绑定。早期完整快照963文件及后期三个reward版本未找到默认HumanLM路径的独立state数值长度扣分；96组CPU原生固定Judge分数对照也未见额外扣分。DAPO的长度惩罚未被HumanLM manager调用，不能照搬称恢复作者D.10。

普通rubric有通用额外/冲突内容惩罚；明确按参考回复长度惩罚的条款适用于response，不足以证明已实现state专用D.10。stricter是软Judge条款，不是自动数词扣分。11/29核查归档中的arXiv27页、作者网站28页和PMLR30页并非同一版本；引用必须具体。[E12；D10_LENGTH_PENALTY_AUDIT_ZH.md]

PMLR来源：https://proceedings.mlr.press/v306/wu26k.html ；PDF：https://raw.githubusercontent.com/mlresearch/v306/main/assets/wu26k/wu26k.pdf 。本地PDF SHA256为2aece2b2663b51312beeafa8b40b3716dbc837c858d8ab7c60fbaa79b2e2ae1d。

现阶段没有已证实的单一四倍冗长根因。已确认的身份/预算问题、局部reward失焦和作者未公开length机制是不同层次的证据，不能拼成已经识别的因果链。给作者邮件只起草，未发送。""")
    add('''## 4. 已有正式test：与论文参考如何比较

预先指定的own175，test3364；不是事后选125峰值，也不是400/403 test。D没有在该正式test测量。以下是旧协议且存在身份问题的复现尝试。[E05；PMLR第18页Table11]''')
    ref={'stance':.499,'emotion':.291,'belief':.269,'value':.469,'goal':.397,'communication':.204}
    testmetrics=test['summary']['metrics'];rows=[['R',f(testmetrics['overall']['mean']),3364,f(.256),f(testmetrics['overall']['mean']-.256,True)]]
    for state in STATES:
        x=testmetrics[state];rows.append(['S_'+state,f(x['mean']),x['count'],f(ref[state]),f(x['mean']-ref[state],True)])
    rows.append(['S六维算术均值',f(test['six_dimension_mean']),3346,f(sum(ref.values())/6),f(test['six_dimension_mean']-sum(ref.values())/6,True)])
    add(table(['指标','我们175','有效n','论文HumanLM参考','数值差'],rows))
    add("""R低约0.01808；S六维均值低约0.01888，但belief的S高于论文参考，不能说每一维都低。此表是数值参照，不是与作者逐例配对的显著性比较。归档complete=false，18条联合S缺失保持missing；有347条test身份兼容问题及prompt口径差异，不能宣称论文数值复现成功。已使用过的test不得再用于选择罚项、提示或checkpoint；后续确认性比较须预先冻结协议并披露已有test使用。""")
    add('''## 5. 公开Base与作者175：独立重评的R/S/D

H为`snap-stanford/humanlm-opinion@4065187f3747cd1730d8fdd6a0b065b687cf3d72`，四分片SHA核验；Q为`Qwen/Qwen3-8B@b968826d9c46dd6066d109eabc6255188de91218`。Q是公开初始化端点，未取得作者原run的独立step0文件。response thinking两模型均开，D均关；同一固定500，身份修复后的协议。[E02]''')
    add(table(['指标','Base','作者175','H−Q','配对n','用户95%','帖子95%'],[
        [k,f(pm[k]['Q_paired_mean']),f(pm[k]['H_paired_mean']),f(pm[k]['difference_left_minus_right'],True),pm[k]['paired_n'],
         ci(pm[k]['user_cluster_95_ci']),ci(pm[k]['post_cluster_95_ci'])] for k in ['R','S_mean','D_mean']]))
    add('''### 5.1 六维端点

S严格共同495例，D500；此处H的S是配对均值，不混入其全部500例均值。''')
    add(table(['state','S Base','S175','ΔS','D Base','D175','ΔD'],[
        [d,f(pm['S_'+d]['Q_paired_mean']),f(pm['S_'+d]['H_paired_mean']),f(pm['S_'+d]['difference_left_minus_right'],True),
         f(pm['D_'+d]['Q_paired_mean']),f(pm['D_'+d]['H_paired_mean']),f(pm['D_'+d]['difference_left_minus_right'],True)] for d in STATES]))
    add("""R改善有样本证据；S总体正、D总体负的区间均跨0，不能说整体D已确认下降。六S+六D共12项的20,000次用户/帖子cluster bootstrap与Bonferroni敏感性检查中，两种聚类都保持正向的是S stance、S communication、D stance、D goal；都保持负向的是D belief、D communication。D value对帖子校正敏感。

communication的S约+0.03235、D约−0.13730，是该Haiku协议下最清晰的分化之一。D belief约−0.06441也稳健；S belief负均值不等于已确认下降。

### 5.2 对RQ1支持什么

- 支持：独立state任务与response体现的state表现不必同步；维度异质性存在。
- 未支持：整体state能力普遍下降；D下降导致R上升；模型完全不使用state；S是R收益的因果中介。
- 只有两个公开端点，不构成同run完整动态；不能定位何时分化。旧run有缺陷，不能把其25/75/125节点接到公开Q/H之间。
- 该response没有消费独立生成的D文本，因而没有直接测D→S的信息传递；这正是后续显式conditioning对照要检验的问题。

|state|Base corr(S,D)|H corr(S,D)|corr(ΔS,ΔD)|
|---|---:|---:|---:|
|stance|0.501|0.584|0.019|
|emotion|0.231|0.211|−0.015|
|belief|0.248|0.340|−0.062|
|value|0.423|0.475|−0.032|
|goal|0.530|0.416|0.190|
|communication|0.354|0.393|0.025|

以上为Pearson描述性点估计，未给相关系数建立多重校正区间。共同样本难度可使同checkpoint相关为正，而逐例改善不同时发生。不能把它当成因果证据。

### 5.3 长度与解析/来源核查

新协议六D均长Q16.04词、H28.44词；communication12.58→46.67词，>15词6.8%→98.8%。H的3000条D全部严格格式有效，两边D均无空/长度截断。最终response均长Q93.454词、H52.024词，反而变短；不能把state扩写等同全输出统一变长。

真实已付8020份prompt与固定官方函数构造逐字一致；7995有效评分、5缺失的原生接受/拒绝规则一致；7000份生成提取一致。没有发现S/D rubric互换、候选/维度/reference错配或分数解析差异。它验证代码/请求一致，不验证每次Judge语义判断正确，更不还原作者历史run override。

Q有5条S在最多5次尝试后仍缺失，H全500有效；缺失敏感性不能单独推翻S正向均值，但抽样区间仍跨0。前100的S差−0.00773，扩到500变+0.01637；新增400为+0.02232。D communication新增400仍约−0.13940。小面板可用于诊断，不应替代完整面板主结论。

### 5.4 与Blog的对应，以及数值版本避免混用

作者Blog使用固定500的response R/S，报告R从step25约0.210到175约0.242，之后略平台化；六维S不同步，communication在Opinion略低于起点。它没有报告本次独立elicitation的D。

我们旧run25→175的R0.19552→0.22432，125有更高观察均值0.23264；没有精确复现作者曲线。公开H新评R0.24034接近Blog175约0.242，只能称端点数量级接近。我们没有作者Blog原始500 IDs，且公开step0→175与Blog25→后续节点起点不同；不能声称完整逐维复现。

旧协议的Base R0.19366／公开H0.24361与新协议0.204104／0.24034是两次独立生成/评分条件，身份处理也不同。不能混成同一曲线或将某一值称为修正后的同一缓存。旧H平均state28.538与新H28.437也属不同生成对照。来源：https://humanlm.stanford.edu/blog_evolution.html 。""")
    add("""## 6. 开放Judge重评：输入未变，测量发生变化

**只重评上述公开Q/H输出；未重评我们的整条0–400轨迹。** 因此尚无证据说明旧run的全部D下降在开放Judge下仍成立。政策文本/think/解码完全复用，改变的是Judge评分、解释、reasoning预算、provider和重试/可用性。

第一轮：Qwen3-32B / DeepInfra FP8，reasoning关闭、T0、max4096；gpt-oss120 / Crusoe标注BF16，reasoning low、T0、max4096。第二轮：Qwen同32B但迁到SiliconFlow FP8、显式thinking、T0.6/top_p0.95/top_k20/max16384；gpt-oss仍Crusoe，medium、T0、max16384。provider或解码同时变化，不能把所有差异归因于thinking一个因素。gpt-oss low本身也是推理配置。

每Judge名义8000主任务：R1000＋S联合1000＋D6000；另同50例×两政策×8任务=800次重复。没有人工盲审。235B Instruct为非thinking，途中停止，不能冒充完整对照。

### 6.1 三项均值：各Judge与Haiku的四方共同样本

每行的Q/H及Haiku共同有效样本才参与比较；不同Judge的S n不同，不能无视样本范围直接比较效应大小。[E02–E04]""")
    rows=[]
    for label,model in judges:
        for metric in ['R','S_mean','D_mean']:
            if model is None:
                x=pm[metric];vals=[x['paired_n'],x['Q_paired_mean'],x['H_paired_mean'],x['difference_left_minus_right']]
            else:
                x=model['metrics'][metric]['endpoint_effect'];vals=[x['common_four_way_n'],x['open_Q_mean'],x['open_H_mean'],x['open_H_minus_Q']]
            rows.append([label,metric,vals[0],f(vals[1]),f(vals[2]),f(vals[3],True)])
    add(table(['Judge','指标','配对n','Base','H175','Δ'],rows))
    add('''### 6.2 六维变化：S

各列为H−Q；Haiku/gpt两列S为495，Qwen非thinking494，Qwen thinking462。四方共同样本导致各列Haiku配对参考也略有不同，详细效应差以原校准表为准。''')
    add(table(['state',*[name for name,_ in judges]],[
        [d,*[f(pm['S_'+d]['difference_left_minus_right'],True) if m is None else f(m['metrics']['S_'+d]['endpoint_effect']['open_H_minus_Q'],True) for _,m in judges]] for d in STATES]))
    add('''### 6.3 六维变化：D

所有列均500例，因此这里的方向差异不能由缺失样本解释。''')
    add(table(['state',*[name for name,_ in judges]],[
        [d,*[f(pm['D_'+d]['difference_left_minus_right'],True) if m is None else f(m['metrics']['D_'+d]['endpoint_effect']['open_H_minus_Q'],True) for _,m in judges]] for d in STATES]))
    add("""R的改善点估计在五种设置都正；S均值也都正。整体D在Haiku略负、四个开放配置均正；belief/value方向明显依赖Judge。D communication在五者均是负点估计，但幅度−0.13730到−0.00794，不能称五者都有相同强度的统计证据。

gpt-oss medium下communication S+0.08518、D−0.05343，用户/帖子名义95%区间均保持方向；Qwen thinking的D communication用户区间跨0。Haiku的belief/communication证据做过12维保守校正，开放Judge此处多数区间仍为探索性的名义区间，不能混称同等多重检验确认。

同三Judge严格共同462例S上，Haiku ΔS+0.02058、Qwen thinking+0.05231、gpt medium+0.07044。gpt medium在其最大495例上的+0.06501与这里不同，是样本口径变化，不是分数被改。

### 6.4 一致性、重复稳定性与有效性

逐例13个核心指标×两政策的Spearman中位数：Qwen非thinking0.42860、gpt low0.50086、Qwen thinking0.35819、gpt medium0.53916。D_mean相关可约0.74–0.78，同时H−Q效应方向仍改变：相关高不保证训练收益一致。预设0.7和±0.02是工程诊断门槛，不是通用人类效度标准。

gpt low的R增益+0.03578虽接近Haiku+0.03624，但效应差95%约[−0.0244,0.0230]，未支持预设±0.02等效范围。gpt medium的D效应差+0.07273，用户95%[0.05925,0.08650]，S效应差+0.04864，用户95%[0.02377,0.07329]；不是一个统一常数偏移能消除的变化。

重复用相同50例两政策，每指标最多100对；MAE是逐例重测分差，不是均值标准误。[E03/E04]""")
    add(table(['Judge','R重复MAE','S_mean重复MAE','D_mean重复MAE','S重复n'],[
        [label,*[f(model['repeats'][k]['mae']) for k in ['R','S_mean','D_mean']],model['repeats']['S_mean']['n']]
        for label,model in judges if model is not None]))
    add("""同请求temperature0仍出现不同分数，但未对Haiku做匹配重复实验，不能给三者稳定性排可信度名次。gpt medium相对low的R/S重复MAE较小，D_mean反而略大；R增益点估计与Haiku的接近程度也不是medium全面更好。

我们没有人工gold label，不能宣布Haiku必然正确或开放模型必然错误，也不能根据哪个Judge产生想要的正结果选型。保留独立协议、共同锚点和测量敏感性披露。用户后续选择成本优先采用开放Judge，是研究设计/预算决策，不是本轮证明等效或训练reward已验收。

### 6.5 覆盖、解析和provider可用性

第一轮Qwen主7998/8000、重复800/800；gpt主8000、重复800。第二轮gpt主8000、重复800；Qwen主7943、重复798，其中R1000/D6000完整，S943/1000。剩余57项均因五次共285个HTTP429无模型输出，不是57次语义评分错误，缺失不补零。Qwen早期失败尝试及退役DeepInfra费用仍计入账目。

第一轮17,598条、第二轮17,541条已接受请求/参数/身份/provider及原生评分重放无mismatch。请求一致性不保证测量有效性或服务端数值确定性。端点单候选评分也不能代替训练四候选联合排序、平分率及优势方向的验收。

235B Instruct按用户要求停止；最后可核实observer进度5241/8000，无重复面板；最后observer与结账快照时点不同。其确认新增费用以最后累计账目扣除第一轮确认费用核算，约2.05美元；不能将未完成样本的均值当完整500对照。[E11/E13]""")
    add('''## 7. 开放与闭源Judge的费用、token和速度

以下是实际确认API用量，非同token报价估算；均为公开两端点各500。含provider退役/解析重试的费用不隐去。CPU/存储预留与未决另列，不把账本缓冲当实付。[E02–E04]''')
    haiku=pub['budget']['api_actual_usd'];cost_rows=[['Haiku4.5',f(haiku),'—',f(haiku),'0.00%','8020（含重试）']]
    names={'qwen32':'Qwen32 non-thinking','gptoss120':'gpt-oss120 low','qwen32_thinking':'Qwen32 thinking','gptoss120_medium':'gpt-oss120 medium'}
    for group in [oss,thinking]:
        for key,b in group['billing'].items():
            cost_rows.append([names[key],f(b['primary_api_usd']),f(b['repeat_api_usd']),f(b['actual_api_usd']),
                              format((1-b['primary_api_usd']/haiku)*100,'.2f')+'%',b['charged_calls']])
    add(table(['Judge','主评分API USD','额外重复API','确认合计API','主评分相对Haiku节省','计费调用'],cost_rows))
    add("""Qwen thinking的主评分未全覆盖，且含退役尝试；其节省比例只是已发生费用比，不是完整8000成功任务的等价报价。Haiku没有本轮同量重复，不能用包含重复的总费用直接比较模型单价。开放Judge费用不等于免费，也不等于训练GPU/政策推理费用一起下降同样比例。""")
    add(table(['Judge','实际输入token','输出token（含reasoning）','成功计费请求平均秒','provider'],[
        [names[key],b['input_tokens'],b['output_tokens_including_reasoning'],format(b['mean_latency_seconds'],'.2f'),'/'.join(b['providers'])]
        for group in [oss,thinking] for key,b in group['billing'].items()]))
    add("""gpt medium相对low输出token约翻倍，确认总API从1.86403到2.75954美元，但仍比Haiku同量主评分便宜很多。Qwen thinking同时换provider/解码/预算，输出token大幅增加，不能把全部费用或时延变化因果归于thinking。

第一轮两模型主评分合计3.58964美元、含重复确认3.94524；原预算账本另有6%缓冲、未决0.13915及CPU/存储1.50预留，保守占用5.82111不是实付。235B停后前三候选确认累计5.99805；thinking两模型确认15.03350，6%缓冲后API账目15.93551＋CPU/存储预留3＋未知上界2.20895=保守占用21.14446，低于25上限。未决不是在途任务持续调用，也不能当作免费。

第一轮开放校准评分阶段约84分钟；thinking最后observer约141.7分钟。并发、240RPM共享门限、provider切换、重试和恢复均影响墙钟，不能从单请求延迟推算自托管吞吐。SiliconFlow成功计费均时约98.29秒，Crusoe medium约5.38秒；只读抽查provider generation_time与本地计时相差约0.08–0.25秒，支持长时延主要在上游，但不能再拆分排队与kernel推理。

全部已确认开放Judge API累计约21.03156美元（含235B未完成阶段，不含未决/CPU/存储）；不是整项目账单，也不是这次汇总新增费用。

### 7.1 已有旧训练成本与系统证据

父276累计step时间22,557.49秒=6.266小时，含保存约299.47秒；首步到末步含恢复间隔6.386小时。历史8卡报价17.52美元/h，窗口GPU估约111.88美元；训练Judge usage确认31.92769美元（含21次CPU probe），两项约143.80美元。它不是全部实验账单：不含setup/idle、全部validation/test/RQ1额外D、延长403、存储、故障或其它pilot。[E10]

累计步时不是完整租期；训练等待Judge时GPU也在计费。完整checkpoint约98GB、推理权重约16.4GB，不能每run永久保留所有optimizer，也不能把存储压力转到本地C盘。代码/环境恢复与真实保存/同run恢复已有历史证据；新Pod和修复后的新condition仍须实际验收。旧HF175/403仅权重，无optimizer，不能冒称精确续训。""")
    add("""## 8. 可以放进final report的结论与不能写的结论

### 8.1 可报告的五项发现

1. **复现尝试与训练动态**：在明确披露兼容缺陷的单run上，R早期改善、后期无持续增益，S与D轨迹明显分化；提供完整节点、有效n、配对区间与负结果，而非把旧run称严格复现成功。
2. **公开模型的独立端点诊断**：在校验模型身份/原生rubric的500例上，H的R提高，communication S升/D降；证明该现象并非只在我们旧权重出现。它仍不是实际心理推断能力的因果结论。
3. **测量协议敏感性**：固定同一生成，换Judge可改变整体D及belief/value的端点变化方向。R改善点估计更一致；communication分化方向较常见但强度依赖Judge。便宜的Judge不能当相同的测量仪器无缝混接。
4. **机制片段与公开复现缺口**：真实reward个案＋原生CPU梯度验证支持局部不良强化可能性；身份bug和有效预算语义是具体实现问题；D.10未公开定义限制严格复现声明。未找到四倍差距的唯一根因。
5. **成本/可用性的经验结果**：实际托管开放Judge可显著降API费用，但thinking、provider和失败重试改变时延/覆盖。应记录实际有效评分每美元及每小时，而不是只引用每百万token价。

### 8.2 不应写入的强断言

- HumanLM或GRPO必然损害真实心理状态推断。
- state reward完全没有进入学习，或我们确定训练成了GRPO-think。
- 越长必然越高分、communication失焦解释全部四倍扩写、某一预算bug已被证明是唯一根因。
- 我们找到了作者length penalty公式，或已证明发布175使用了某stricter/48-token开关。
- 开放Judge与Haiku等效、Haiku就是gold、启用thinking保证更好/更稳定。
- 公开Base/175端点等于完整Blog曲线；validation数值等于正式test；修复预处理能自动修复旧模型。
- B/C/N/D、P0罚项或RQ3已经证明有效：当前没有可核实的新训练结果支持这些结论。A是已完成H端点的精确复用基准，不是新的训练成果。

### 8.3 12月2日新增整理：A基准已免费复用，研究Judge已冻结

另一工作session已把H/medium既有结果正式整理为A（冻结作者175、persona/context→response，不外加六维state）。A的R=0.197060、S均值=0.31322767、D参考=0.25132067，均为H完整500例；上文校准效应表的H S=0.31233434使用共同495例。两者样本不同，没有重评分。A正式response评测只需要R/S；D是独立RQ1参照，未被A response消费。[E14]

后续研究统一冻结gpt-oss-120b/Crusoe BF16/medium/T0/max16384，保留官方rubric和解析。它是成本驱动的研究协议选择，不是已证明与Haiku等效，也不是恢复了作者GPT-5-mini训练Judge。历史结果维持原协议，不混写。尚未运行四候选联合评分/顺序/重复诊断，不能据端点校准宣布训练reward已验收。

B/C/D及RQ3共享的第二阶段state-conditioned response prompt仍待讨论；现有append_states仅原型。A/B/C/N/D作业和模块已准备不代表训练完成。另一session的本地针对性记录为42通过、1依赖跳过；这是工程检查，不是新GPU/科学结论。本次只读纳入进展，不修改其配置或进行任何执行。

### 8.4 RQ定位与早期代码的先例

RQ1是描述性诊断，不是预设所有维度都应单调改善的假设，也不作因果中介分析。后续RQ2的核心仍是A/B/C/N：冻结H predictor、共享预测cache、独立responder及匹配N，最终看held-out R。P0 communication/长度干预可以解释机制，但仅变短不等于state语义或系统R改善。

早期源码已有reward≥0.9时的state逐层推进/追加，以及包含response的逆reward层级采样。因此不应声称首创“先state再response”或adaptive sampling；本项目的可区分点是冻结预测器、明确接口、独立优化和预算匹配对照。D及专家化RQ3尚需实际证据；接口实现不是科学结果。未做完独立文献新颖性审查。

TA口头反馈据用户转述：详实记录的负结果可构成valid model attempt；费用高时可以考虑开放Judge。报告可据此合理限定scope，但这不是豁免已知bug或实验正确性的正式公开课程规则。

## 9. 建议报告图表与证据编排

- 图1：旧run R/S/D 0–400曲线，标题明确single-run reproduction attempt、已知identity问题；已有rq1_trajectories_0_400.png。
- 图2：旧run六维S/D轨迹＋state词数/格式；已有rq1_six_dimensions_0_400.png及本材料表2。
- 图3：公开Q/H三指标及六维配对变化，区分总体和维度校正结论；不要拼接旧run中间点。
- 图4：同生成的跨JudgeΔR/ΔS/ΔD及communication，另列覆盖和CI；同图S须用共同样本，不能混用462与495。
- 表1：配置/数据/模型与已知差异；表2：reward与梯度案例及边界；表3：费用/重测MAE/有效覆盖；附录列完整节点、解析回放、缺失/多重比较与固定版本。

旧图已经存在于历史报告目录，不在本次另下载原始输出或新建大体积图件。Report可以诚实组织为“复现尝试→独立公开权重诊断→Judge敏感性→后续干预设计”，不必把所有技术追溯写成主要研究贡献。正文保留与RQ直接相关的证据，完整工程记录放附录。

## 10. 证据索引与重建边界

免费重建命令：` .venv-local/bin/python scripts/build_final_report_evidence.py --historical <旧RQ1报告目录> --audit-root /home/ruich/workspace/repos/cs329h-reproduction-audit`，在本研究repo根目录运行；不需要key或网络。

以下JSON均为本机已有的小型聚合/审计；路径与SHA用于追溯，不是原始数据公开许可。Handoff和专项报告提供解释；本材料的数值表直接由这些聚合生成。原始私有记录仍在Pod/HF/Modal。""")
    add(table(['ID','文件','字节','SHA256'],[[x['id'],x['path'],x['bytes'],x['sha256']] for x in sources]))
    add("""Handoff位于Windows代码/文档镜像HumanLM_Pod_Restart_20261129/HUMANLM_HANDOFF_FOR_PLANNING_20261129_ZH.md；旧审计目录docs含JUDGE_DRIFT_LONGITUDINAL_ZH.md、STATE_REWARD_GRADIENT_AUDIT.md、D10_LENGTH_PENALTY_AUDIT_ZH.md。现研究目录docs：RQ1_PUBLIC_ENDPOINT_500_RESULTS_ZH.md、OPEN_JUDGE_CALIBRATION_RESULTS_20261201_ZH.md、THINKING_JUDGE_RESULTS_20261201_ZH.md。

远端原始证据：旧run/HF归档revision42d9d4b321aacfb57ced2040f839d3fdd70f9bb0；公开端点Modal `/research/rq1-public-qh-20261130/v500`；开放low阶段`/research/open-judge-calibration-20261201`；thinking阶段`/research/open-judge-thinking-20261201`。235B阶段已停止，未取得完整矩阵。

本次未追加Judge、模型推理、GPU或正式test；未修改现有并行session的实验配置，也未将本材料自动推送到GitHub。汇总只是final report素材，不能代替最终稿的数据使用/统计声明。""")
    output=Path(output);output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text('\n'.join(blocks))
    # Only the selected numerical tables and provenance are persisted; no raw generations.
    summary={'date':'2026-12-02 America/Toronto','source_registry':sources,
             'old_trajectory':[x for x in old['trajectory'] if x['step'] in old['steps']],
             'public_endpoint_metrics':pm,'public_output_diagnostics':pub['output_diagnostics'],
             'judge_endpoint_tables':{label:{k:m['metrics'][k]['endpoint_effect'] for k in m['metrics']} for label,m in judges if m is not None},
             'judge_billing':{**oss['billing'],**thinking['billing']},
             'historical_own_trajectory_rejudged_by_open_models':False,
             'new_judge_calls':0,'new_model_calls':0,'new_gpu_jobs':0}
    evidence_json=Path(evidence_json);evidence_json.parent.mkdir(parents=True,exist_ok=True)
    evidence_json.write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    return {'report':str(output),'report_bytes':output.stat().st_size,'aggregate_bytes':evidence_json.stat().st_size,
            'source_count':len(sources),'new_paid_calls':0}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--historical',type=Path,required=True)
    p.add_argument('--audit-root',type=Path,required=True)
    p.add_argument('--output',type=Path,default=ROOT/'docs/FINAL_REPORT_EVIDENCE_RECAP_20261202_ZH.md')
    p.add_argument('--evidence-json',type=Path,default=ROOT/'artifacts/final-report-evidence-recap-20261202.json')
    args=p.parse_args();print(json.dumps(build(args.historical,args.audit_root,args.output,args.evidence_json),ensure_ascii=False))

if __name__=='__main__':main()
