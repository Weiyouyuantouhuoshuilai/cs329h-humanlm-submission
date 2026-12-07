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
    add("""# HumanLM evidence summary, November 28 to December 2, 2026

This report compiles existing aggregates from /home/ruich/workspace/repos/cs329h-research. It reads saved results and does not need a model, Judge, GPU or network. It neither changes configurations nor computes new intervals.

## 0. Measures and protocols

|Symbol|Output|Measure|
|---|---|---|
|R|Final response|Overall alignment with the human reply, the main system outcome.|
|S_d|Final response|State expressed in the reply, scored jointly across six dimensions.|
|D_d|Separately prompted state description|Consistency with a state supported by the human reply.|

The November 29 report used C for D. D here avoids confusion with experiment C. The two state measures use different tasks, outputs and rubrics. Training batch rewards are recorded separately.

1. **Historical run.** Trained through 276 and continued to 403. The final fixed-panel evaluation is at 400. It used a known identity compatibility defect and different effective generation budgets.
2. **Released Q/H endpoints.** Qwen3-8B and released Opinion175 on the same historical 500 examples with corrected identity handling.
3. **Open Judge rescoring.** Reuses all released Q/H generations under new Judges. It does not cover the full historical 0–400 trajectory.

The 500-example panels cover 384 users and 20 posts. Clustered intervals condition on the panel, sampled generations and Judge. Example-level S/D means require six valid outcomes. Pairing uses common valid IDs. Missing scores remain missing.

Historical training and analysis ran November 28–29. The implementation audit and archive followed on November 29. Released endpoints expanded from 100 to 500 examples November 30. Judge calibration ran December 1. This report describes progress through December 2.""")
    add("""## 1. Historical run and trajectory

Run opinion-joint-276-runpod-20261128 used eight A100 SXM 80 GB GPUs, single-node FSDP and rollout TP1. It used Qwen3-8B initialization and reference, HumanLM recipe 6a7dbd3f143fc0a9af599ed7a458fc503341f846, VERL 32705dc135c9a4a06f359361b3d394610ad07e0c and a compatibility overlay.

The seven tasks share one policy. Global batch 32 and group size 4 give 128 trajectories. A global mini-batch of 16 trajectories gives eight optimizer updates per step. GRPO uses a constant 1e-6 learning rate, no warm-up and low_var_kl weighted .001. GPT-5-mini supplies training rewards and Haiku 4.5 scores validation. State thinking is off and response thinking is on. The run resumed its own step-2 checkpoint. At 276 it had 8,832 groups, 35,328 trajectories and 2,208 optimizer updates. The continuation from the complete step-276 checkpoint used a 550-step horizon and stopped at 403.

The authors report a 276-step run. The current half subset has 18,895 rows, or 132,265 seven-task inputs and about 4,133 batches per epoch at batch 32 with drop_last. The historical author manifest is unknown.

The rows give available-example means under the historical protocol. [E01]""")
    add(table(['Step','R','Mean S','Mean D','Complete S n','Complete D n'],[
        [step,f(lookup[step,'R']['mean']),f(lookup[step,'S_mean']['mean']),f(lookup[step,'C_mean']['mean']),
         lookup[step,'S_mean']['n'],lookup[step,'C_mean']['n']] for step in old['steps']]))
    add("""The highest observed R is at 125, with roughly .23 at 200 and 225. Later steps show no sustained gains. S generally increases, and D briefly rises at 25 before its decline. The observed maximum alone cannot establish an optimal training length.

### 1.1 Paired results

These are the original 5,000-draw user-cluster bootstrap and post-cluster sensitivity intervals. [E01]""")
    wanted=[(125,0,'R'),(400,0,'R'),(400,0,'S_mean'),(400,0,'C_mean'),(400,276,'R'),(400,276,'C_mean'),(400,350,'R'),(400,350,'C_mean')]
    rows=[]
    for late,early,metric in wanted:
        items=[x for x in old['contrasts'] if (x['late'],x['early'],x['metric'])==(late,early,metric)]
        if not items:continue
        x=items[0];rows.append([f'{late}−{early}',metric.replace('C_','D_'),x['n'],f(x['mean_difference'],True),ci(x['user_ci95']),ci(x['post_ci95'])])
    add(table(['Comparison','Outcome','Paired n','Change','User 95%','Post 95%'],rows))
    add("""The R gain at 125 relative to Base has stronger evidence than the gain at 400. The 400-minus-125 nominal interval is negative but sensitive to peak selection and Holm adjustment. D drops by about .141. All six D dimensions pass the original 12-outcome BH-FDR analysis. S gains are clearer for belief, value and goal. Emotion is clustering-sensitive, stance does not pass FDR and communication is nearly flat.

### 1.2 Six S trajectories

Each cell averages valid examples at its checkpoint. Each response receives six jointly assigned S scores. [E01]""")
    add(table(['step',*STATES],[[step,*[f(lookup[step,'S_'+d]['mean']) for d in STATES]] for step in old['steps']]))
    add("""### 1.3 Six D trajectories

The old C field is labeled D. Missing goal at 350 and stance at 400 can cause slight differences between the complete-case mean and an average of per-dimension means. [E01]""")
    add(table(['step',*STATES],[[step,*[f(lookup[step,'C_'+d]['mean']) for d in STATES]] for step in old['steps']]))
    add("""### 1.4 Correlations at three levels

- Over eleven checkpoint means, descriptive R–D correlation is about −.647. Checkpoints are dependent.
- Across examples at 400, R–D is about +.685, R–S +.632 and S–D +.605.
- For paired Base-to-400 changes, ΔR–ΔD is about +.145 and ΔR–ΔS +.338. Among 499 examples, 176 have rising R and falling D, 171 both fall, 29 both rise and 14 have falling R and rising D. The rest include ties.

Shared example difficulty, reference replies and Judge can contribute to these associations. The analysis does not estimate mediation. [E01]""")
    add("""## 2. Length, task adherence and reward

### 2.1 Fixed-panel outputs

The table covers direct state descriptions. [E01]""")
    add(table(['Step','Mean words','Median words','Over 15 words','Valid tags','Empty','Length stops / 3000'],[
        [x['step'],format(x['mean_words'],'.2f'),format(x['median_words'],'.1f'),format(x['over15_rate']*100,'.2f')+'%',
         format(x['strict_format_rate']*100,'.2f')+'%',x['empty'],x['length_finish_count']] for x in old['style']]))
    add("""At 400, 99.97% of tags are valid, with no empty or truncated state output. One missing D score cannot account for the decline from .286 to .145. At historical 175, all 3,000 direct states end on the target tag, with at most 562 generated tokens out of 1,024.

### 2.2 Historical 175 versus released 175

The November 29 generation-only comparison includes 3,000 states per model. Mean lengths are 108.1347 and 28.5380 words, or 3.79 times. This precedes the separate November 30 reevaluation. [E06]""")
    add(table(['State','Released 175 words','Historical 175 words','Length ratio','Released reply-opening proxy','Historical proxy'],[
        [x['task'],format(x['official175_mean_words'],'.2f'),format(x['own175_mean_words'],'.2f'),format(x['own_official_ratio'],'.2f')+'×',
         format(x['official_reply_prefix_rate']*100,'.1f')+'%',format(x['own_reply_prefix_rate']*100,'.1f')+'%'] for x in length['rows']]))
    add("""Goal has the largest relative length increase. A reply-like opening heuristic is more common in the released model at 46.43% versus 24.60%. This is an automated proxy. Some long outputs elaborate across state dimensions rather than address the user.

Complete-tag responses average 46.21 words for the release (n=497) and 88.85 for the historical run (n=467). Thinking averages 313.23 and 414.28 words, generated tokens 479.36 and 671.95, and length stops 3/500 and 33/500. This comparison uses different valid subsets. [Handoff §5.4]

### 2.3 Off-dimension reward examples

A 13-word communication description earns zero and a 303-word reply earns .75 in the same group. Another group gives a nine-word description .067 and a 51-word reply .783. The correct prompt describes communication style, but the Judge extracts stance, responsibility and advice. The native parser accepts the same scores.

The first group scores [0.33, 0.38, 0, 0.75]. The 13-word candidate has native GRPO advantage −1.18860 and a log-probability derivative of +.29715. For the 303-word candidate the values are +1.25373 and −.31343. The local policy loss favors the longer output. Shared updates also combine gradients from other candidates.

The cases establish a possible path from off-dimension feedback to off-task reinforcement. They do not measure its contribution to the overall historical length difference. [E09 and STATE_REWARD_GRADIENT_AUDIT.md]

### 2.4 Audit across dimensions and phases

The assistant examined 96 groups, eight per task from steps 1–50 and eight from 176–276, with phase, step and scores hidden. The audit found 30 off-dimension, 46 mixed and 20 aligned groups. This was a qualitative assistant audit. [E07]""")
    add(table(['State','Early off-dimension / 8','Late / 8','Total / 16','Mixed / 16'],[
        ['stance',0,0,0,9],['emotion',1,2,3,12],['belief',5,7,12,4],['value',2,5,7,8],['goal',0,2,2,8],['communication',3,3,6,5]]))
    add("""Off-dimension examples include conflating belief and value, judging the wrong person and replacing the requested dimension with response content. The sampled rate rises from 11/48 to 19/48 with an exploratory p-value of .0756.

Of 8,809 requests, the longitudinal pass reads 8,805 groups and 34,137 deduplicated candidates, including 7,565 state groups. The native replay reads 8,806 groups and 34,140 candidates. Phase alignment uses provider time and mtime proxies. The deduplicated sample does not cover all rollouts.

|State|Words 1–50|51–100|101–175|176–276|Early longest minus shortest reward|Late longest minus shortest reward|
|---|---:|---:|---:|---:|---:|---:|
|stance|25.33|75.05|101.34|138.71|+0.0006|+0.0086|
|emotion|23.75|43.74|91.25|144.38|+0.0146|+0.0134|
|belief|21.21|43.36|94.66|134.12|+0.0439|+0.0079|
|value|22.62|62.55|92.29|144.84|+0.0301|+0.0111|
|goal|17.38|36.50|83.91|110.03|−0.0011|−0.0006|
|communication|13.26|29.89|48.78|132.34|+0.0517|+0.0033|

Across 129 early communication groups, the longest-minus-shortest reward gap is +.0517 with step-cluster interval [.0052,.0919]. In 479 late groups it is +.0033 and crosses zero. Across 55 early groups with both ≤15-word and longer candidates, the longer ones score .06854 better on average. Content differs, and late groups rarely include short candidates. [JUDGE_DRIFT_LONGITUDINAL_ZH.md]

### 2.5 State rewards in the actor update

The CPU fixture runs the native reward manager, GRPO, policy loss and actor.update_policy with a small embedding/linear model, synthetic tokens and cached rewards. Seven tasks, four candidates and eleven interventions show nonzero gradients and updates for each state task. Zero and tied controls give zero. Norms are .26020 for all rewards, .22194 for state and .08837 for response. Additivity error is 2.78e−17, with agreeing early and late native versions. [E09]

This weighs against a disconnected state reward. Historical Qwen/FSDP gradients and complete batch/log-probability data were not available. Twenty-one of the last 29 state groups at step 276 were non-tied.

### 2.6 Offline length penalties

We replayed 6,942 distinct, nonempty four-candidate state groups, including 1,117 communication groups. We excluded 623 with irrecoverable candidate mappings. The replay varies target length 15/30/60 words, coefficient .01/.03/.05/.10, and clipping at zero. [E08]

|Communication, 30 words|Native|λ .03 without clipping|λ .03 clipped at zero|λ .05 clipped at zero|
|---|---:|---:|---:|---:|
|Tied groups|32.05%|7.70%|23.01%|24.44%|
|Longest candidate with positive advantage|38.76%|30.71%|30.53%|27.75%|

GRPO removes common offsets. A small relative penalty can reorder previously tied candidates. Without clipping, valid long candidates can fall below invalid zeros. Clipping can restore ties. This replay measures changes in learning signals, with effects on trained output still unknown.""")
    add("""## 3. Implementation audit

|Question|Verified|Open|
|---|---|---|
|Response S rubric used for state training|All 8,809 training prompts match the selected public template. Mapping agrees on 1,324 communication groups.|Historical overrides and semantic Judge quality.|
|State reward reaches learning|Native CPU updates are nonzero and controls agree.|Actual historical Qwen/FSDP gradients.|
|Identity compatibility|Missing HUMAN markers affect 3,023/18,895 train rows, 35/500 validation and 347/3,364 test.|Effects of the flawed training inputs.|
|Response budget|The old V1 server default differs from the retained 1,024-token budget, reproduced with a fixture.|Contribution to the overall length gap.|
|Stopping and parsing|Historical 175 states stop at the intended tag. Native parsing and CPU 4-gram tests pass.|Exact equivalence in GPU runs.|
|Sampler|The official VERL stateful RandomSampler is used.|Effect of earlier ordering differences.|
|Training branch|Seven-task mixed heterogeneous thinking matches the method and later public recipe.|Exact published checkpoint configuration.|
|Stricter variant|An earlier Judge template exists.|Whether the release used it.|

The isolated identity fix corrects missing target-user markers. After excluding 35 affected validation rows, the step-400-minus-Base D change is −.14454 [−.15810,−.13031]. The filtered validation cannot isolate effects of the training inputs.

For prompts of 1,000/2,048/4,519/5,120 tokens, the earlier V0 response cap is 1,024. V1 defaults are 5,144/4,096/1,625/1,024, with only the first 1,024 kept for training. About .75%–.96% of retained historical sequences reach 1,024. Pre-slice lengths and request traces were unavailable. The corrected adapter passes 1,024 explicitly and had yet to run training.

The 48-token field is read in the hierarchical separate_generation path. The mixed augmentation path does not consume it. Switching branches changes inputs and task progression.

### 3.1 Training and evaluation data flow

Opinion rows include persona, thread context and the reference response. Identity logic tags target-user history as HUMAN. Seven-task augmentation supplies the frozen rows to the official sampler. Each input produces four candidates scored by the corresponding state_reward or response_reward. GRPO converts relative rewards to token-level policy advantages and applies KL against Qwen. The tasks share a policy.

Fixed-panel evaluation scores one response for R and six S dimensions and separately prompts for six D outcomes. The A response does not consume those D generations. Online reward, loss and fixed-panel scores measure distinct quantities.

### 3.2 D.10 and paper provenance

The 30-page PMLR paper, page 18, reports latent-state length inflation and a training penalty without giving its unit, threshold, coefficient, formula or relation to the released 175 checkpoint. Our search of 963 early files and three later reward versions found no separate numeric state penalty on the default HumanLM path. A native CPU replay with rewards fixed on 96 groups produced no extra deduction. The HumanLM manager does not call the DAPO penalty.

The ordinary rubric penalizes extraneous or conflicting content. Reference-length language applies to responses. The stricter variant adds an instruction for the Judge. The archived arXiv, author-site and PMLR versions have 27, 28 and 30 pages. [E12]

PMLR paper https://proceedings.mlr.press/v306/wu26k.html. PDF https://raw.githubusercontent.com/mlresearch/v306/main/assets/wu26k/wu26k.pdf. PDF SHA-256 2aece2b2663b51312beeafa8b40b3716dbc837c858d8ab7c60fbaa79b2e2ae1d.

The cause of the full length gap remains open. Identity handling, generation budgets, reward drift and the unpublished length penalty are distinct uncertainties. The email to the authors remained a draft.""")
    add("""## 4. Historical test evaluation

The prespecified historical checkpoint 175 used 3,364 test examples. D was outside the test scope. The comparison uses the old protocol with the identity issue. [E05 and PMLR Table 11, p. 18]""")
    ref={'stance':.499,'emotion':.291,'belief':.269,'value':.469,'goal':.397,'communication':.204}
    testmetrics=test['summary']['metrics'];rows=[['R',f(testmetrics['overall']['mean']),3364,f(.256),f(testmetrics['overall']['mean']-.256,True)]]
    for state in STATES:
        x=testmetrics[state];rows.append(['S_'+state,f(x['mean']),x['count'],f(ref[state]),f(x['mean']-ref[state],True)])
    rows.append(['Six-dimension mean S',f(test['six_dimension_mean']),3346,f(sum(ref.values())/6),f(test['six_dimension_mean']-sum(ref.values())/6,True)])
    add(table(['Outcome','Historical 175','Valid n','Paper HumanLM reference','Difference'],rows))
    add("""R is about .01808 lower and mean S .01888 lower. Belief S is higher. This compares published means without a paired test. The archive is incomplete with 18 missing S results, 347 identity-affected rows and a prompt difference. Record this use of the test set in any later protocol.""")
    add("""## 5. Independent Q/H endpoint evaluation

H is snap-stanford/humanlm-opinion@4065187f3747cd1730d8fdd6a0b065b687cf3d72 with four verified shards. Q is Qwen/Qwen3-8B@b968826d9c46dd6066d109eabc6255188de91218. The author's exact step-0 checkpoint is unavailable. Response thinking is on and D thinking off for both on the same 500 examples with corrected identity handling. [E02]""")
    add(table(['Outcome','Base','Released 175','H−Q','Paired n','User 95%','Post 95%'],[
        [k,f(pm[k]['Q_paired_mean']),f(pm[k]['H_paired_mean']),f(pm[k]['difference_left_minus_right'],True),pm[k]['paired_n'],
         ci(pm[k]['user_cluster_95_ci']),ci(pm[k]['post_cluster_95_ci'])] for k in ['R','S_mean','D_mean']]))
    add("""### 5.1 Per-dimension endpoints

S uses the 495 common-valid examples and D all 500. The paired H value uses that common subset.""")
    add(table(['state','S Base','S175','ΔS','D Base','D175','ΔD'],[
        [d,f(pm['S_'+d]['Q_paired_mean']),f(pm['S_'+d]['H_paired_mean']),f(pm['S_'+d]['difference_left_minus_right'],True),
         f(pm['D_'+d]['Q_paired_mean']),f(pm['D_'+d]['H_paired_mean']),f(pm['D_'+d]['difference_left_minus_right'],True)] for d in STATES]))
    add("""R improves. Intervals for positive mean S and negative mean D cross zero. In 20,000 user/post draws with Bonferroni sensitivity over twelve outcomes, S stance, S communication, D stance and D goal remain positive under both clustering units. D belief and D communication remain negative. D value is sensitive to post clustering.

Communication S changes by about +.03235 and D by −.13730. Belief D falls about .06441 and belief S has a negative point estimate.

### 5.2 RQ1 interpretation

- Direct state consistency and response-expressed state alignment follow different trajectories across dimensions.
- Overall state decline, causal tradeoffs, latent state use and causal mediation remain open.
- Two public endpoints cannot locate where the divergence happens. The old trajectory also has a known implementation defect.
- Native responses do not use the separately generated D descriptions as inputs. Explicit conditioning tests this connection separately.

|state|Base corr(S,D)|H corr(S,D)|corr(ΔS,ΔD)|
|---|---:|---:|---:|
|stance|0.501|0.584|0.019|
|emotion|0.231|0.211|−0.015|
|belief|0.248|0.340|−0.062|
|value|0.423|0.475|−0.032|
|goal|0.530|0.416|0.190|
|communication|0.354|0.393|0.025|

These Pearson correlations are descriptive and unadjusted. Common sample difficulty can produce positive cross-example correlation while paired changes diverge.

### 5.3 Length and request audit

Direct states average 16.04 words for Q and 28.44 for H. Communication grows from 12.58 to 46.67 words, with the share over 15 words moving from 6.8% to 98.8%. All 3,000 H states have valid tags. Both models have zero empty or truncated D outputs. Response length decreases from 93.454 to 52.024 words.

All 8,020 paid prompts agree verbatim with the frozen official functions. Native scoring rules agree on 7,995 accepted and five missing results. Extraction agrees on all 7,000 generations. This checks request and parser consistency. Model judgments and original author overrides remain separate questions.

Five Q S scores remain missing after five attempts. H has all 500. S changes by −.00773 on the first 100, +.01637 over 500 and +.02232 on the added 400. Communication D remains negative on the added 400 at −.13940. The overall S interval crosses zero.

### 5.4 Author blog comparison

The blog evaluates R and S on a fixed 500. Opinion R grows from about .210 at step 25 to .242 at 175 and levels off. S varies by state and communication falls slightly below its starting point. Standalone D is unavailable.

Our historical R grows from .19552 to .22432 at 25 and 175 with .23264 at 125. Released H re-evaluation gives .24034, near the blog's .242. The blog sample IDs are unavailable and the public Q/H comparison starts at a different point.

Historical Base/H .19366/.24361 and independent Q/H .204104/.24034 belong to distinct generation and scoring protocols with different identity handling. The average H state lengths 28.538 and 28.437 likewise come from separate generations. See https://humanlm.stanford.edu/blog_evolution.html.""")
    add("""## 6. Open Judge rescoring

The calibration holds the released Q/H generations fixed. It does not rescore the 0–400 historical trajectory. Judge, reasoning budget, provider and retries change.

Round one uses Qwen3-32B on DeepInfra FP8, thinking off, T0 and max 4,096, and gpt-oss-120b on Crusoe BF16 with low reasoning, T0 and max 4,096. Round two uses Qwen on SiliconFlow FP8 with thinking on, T.6, top_p .95, top_k 20 and max 16,384, and Crusoe gpt-oss with medium, T0 and max 16,384. Provider, decoding and reasoning all vary.

Each Judge has 8,000 primary jobs (1,000 R, 1,000 S, 6,000 D) and 800 repeats on 50 shared examples from both policies. There was no blinded human review. The 235B Instruct run without thinking was partial.

### 6.1 Aggregate means on common valid examples

Each row uses common Q/H results from Haiku and the given Judge. Common S subsets vary by Judge. [E02–E04]""")
    rows=[]
    for label,model in judges:
        for metric in ['R','S_mean','D_mean']:
            if model is None:
                x=pm[metric];vals=[x['paired_n'],x['Q_paired_mean'],x['H_paired_mean'],x['difference_left_minus_right']]
            else:
                x=model['metrics'][metric]['endpoint_effect'];vals=[x['common_four_way_n'],x['open_Q_mean'],x['open_H_mean'],x['open_H_minus_Q']]
            rows.append([label,metric,vals[0],f(vals[1]),f(vals[2]),f(vals[3],True)])
    add(table(['Judge','Outcome','Paired n','Base','H175','Δ'],rows))
    add("""### 6.2 Six S dimensions

Changes are H−Q. Haiku/gpt-oss share 495 examples, Qwen without thinking has 494 and Qwen with thinking has 462. The matched Haiku reference depends on the common subset.""")
    add(table(['state',*[name for name,_ in judges]],[
        [d,*[f(pm['S_'+d]['difference_left_minus_right'],True) if m is None else f(m['metrics']['S_'+d]['endpoint_effect']['open_H_minus_Q'],True) for _,m in judges]] for d in STATES]))
    add("""### 6.3 Six D dimensions

Each column uses 500 examples.""")
    add(table(['state',*[name for name,_ in judges]],[
        [d,*[f(pm['D_'+d]['difference_left_minus_right'],True) if m is None else f(m['metrics']['D_'+d]['endpoint_effect']['open_H_minus_Q'],True) for _,m in judges]] for d in STATES]))
    add("""R and mean S improve under all five settings. Overall D is slightly negative under Haiku and positive under all four open settings. Belief and value depend on the Judge. Communication D is negative under all five at magnitudes from .13730 to .00794.

gpt-oss medium gives communication S +.08518 and D −.05343, with signs retained by nominal user and post intervals. Qwen thinking has a user interval crossing zero for communication D. The Haiku belief and communication results were checked under twelve-outcome adjustment. Open Judge intervals here are mostly nominal.

On 462 common S examples, changes are +.02058 Haiku, +.05231 Qwen thinking and +.07044 gpt-oss medium. The gpt-oss medium effect on its 495 common examples is +.06501.

### 6.4 Agreement, repetition and validity

Median within-policy Spearman correlations across 13 outcomes are .42860 for Qwen without thinking, .50086 for gpt-oss low, .35819 for Qwen thinking and .53916 for gpt-oss medium. Mean D averages may correlate .74–.78 and yield different effect directions. The .7 and ±.02 thresholds are engineering diagnostics.

gpt-oss low R gains .03578 versus Haiku .03624, but the difference interval [−.0244,.0230] exceeds ±.02. gpt-oss medium effect differences are +.07273 for D with user interval [.05925,.08650] and +.04864 for S [.02377,.07329].

Repeats cover the same 50 examples under both policies with up to 100 pairs per metric. MAE measures the absolute difference between repeated scores. [E03/E04]""")
    add(table(['Judge','R repeat MAE','Mean S repeat MAE','Mean D repeat MAE','S repeat n'],[
        [label,*[f(model['repeats'][k]['mae']) for k in ['R','S_mean','D_mean']],model['repeats']['S_mean']['n']]
        for label,model in judges if model is not None]))
    add("""Temperature-zero repeat requests can vary. Matching Haiku repeats are unavailable. gpt-oss medium has lower R/S and slightly higher D repeat MAE than low. Its R effect is farther from Haiku's.

There are no gold human ratings. The cost-based decision to use an open Judge leaves measurement equivalence and training reward performance open.

### 6.5 Coverage and native parsing

Round one Qwen completes 7,998 primary and 800 repeat jobs and gpt-oss completes 8,000/800. Round two gpt-oss again completes 8,000/800 and Qwen completes 7,943/798, with all R and D and 943 S. Five retries for each of 57 missing Qwen S scores yielded 285 HTTP 429s without model output. Retired attempts remain in the ledger.

The audits replay 17,598 and 17,541 accepted requests and find no mismatched settings, identity, provider or native parses. Single-candidate endpoints cannot establish four-candidate training rankings, tie rates or advantages.

235B Instruct stopped at a last verified 5,241/8,000 without repeats. The last billing and progress snapshots differ in time. Confirmed additional spend was about USD 2.05. [E11/E13]""")
    add("""## 7. Confirmed API spending, tokens and latency

These receipts cover 500 examples for each released endpoint. Totals include provider and parser retries. Compute/storage reserves, fee buffers and pending charges are separate. [E02–E04]""")
    haiku=pub['budget']['api_actual_usd'];cost_rows=[['Haiku4.5',f(haiku),'—',f(haiku),'0.00%','8020 including retries']]
    names={'qwen32':'Qwen32 non-thinking','gptoss120':'gpt-oss120 low','qwen32_thinking':'Qwen32 thinking','gptoss120_medium':'gpt-oss120 medium'}
    for group in [oss,thinking]:
        for key,b in group['billing'].items():
            cost_rows.append([names[key],f(b['primary_api_usd']),f(b['repeat_api_usd']),f(b['actual_api_usd']),
                              format((1-b['primary_api_usd']/haiku)*100,'.2f')+'%',b['charged_calls']])
    add(table(['Judge','Primary API USD','Repeat API USD','Confirmed total API USD','Primary savings vs Haiku','Billed calls'],cost_rows))
    add("""Qwen thinking has incomplete primary coverage and includes retired attempts. Savings refer to realized spend and coverage. Haiku has no matching repeats. The API bill excludes policy inference and training.""")
    add(table(['Judge','Input tokens','Output tokens including reasoning','Mean billed request seconds','Provider'],[
        [names[key],b['input_tokens'],b['output_tokens_including_reasoning'],format(b['mean_latency_seconds'],'.2f'),'/'.join(b['providers'])]
        for group in [oss,thinking] for key,b in group['billing'].items()]))
    add("""gpt-oss medium nearly doubles output tokens over low. Confirmed cost increases from USD 1.86403 to 2.75954, still below comparable Haiku primary scoring. Qwen thinking also varies provider, decoding and token budget.

First-round primary cost was USD 3.58964 and with repeats USD 3.94524. Including 6% buffer, .13915 pending and 1.50 compute/storage reserve brought ledger exposure to 5.82111. The partial 235B run brought confirmed prior spend to 5.99805. Thinking models cost 15.03350 confirmed, with 15.93551 buffered API, 3 reserve and 2.20895 pending upper bound, for 21.14446 against a 25 cap.

First-round open scoring took about 84 minutes. Thinking reached its last observed progress after about 141.7 minutes. The 240 RPM shared limit, concurrency, provider switching and retries affect wall time. Successful billed calls average 98.29 seconds on SiliconFlow and 5.38 on Crusoe medium. Spot-checked provider timing is within .08–.25 seconds of local duration.

Confirmed aggregate open Judge spend is about USD 21.03156, including partial 235B and excluding pending, CPU and storage charges.

### 7.1 Historical training and recovery

The first 276 training steps accumulate 22,557.49 seconds (6.266 hours) with 299.47 seconds of checkpoint work. First-to-last duration including resume is 6.386 hours. At USD 17.52 per hour, eight GPUs cost about 111.88 over that window. Confirmed Judge training cost is 31.92769 including 21 CPU probes, for 143.80 combined. This excludes setup, idle time, validation, test, extra D, continuation, storage and other pilots. [E10]

GPU charges accrue while waiting for the Judge. A resumable checkpoint is about 98 GB and inference weights about 16.4 GB. Old-pod same-run checkpoint resume was tested. HF checkpoints 175/403 contain weights only. A new pod and corrected condition still needed GPU verification.""")
    add("""## 8. Findings at the December 2 snapshot

### 8.1 Supported observations

1. The historical trajectory shows early R gains, no sustained late gain and a separation of S and D. The single run has documented compatibility issues.
2. The released checkpoint raises R and shows rising communication S and falling communication D on the audited panel.
3. Swapping Judges with text fixed can reverse overall D, belief and value effects. R changes agree better in direction. Communication effect strength varies.
4. Reward cases and native gradients establish a local off-task learning signal. Identity and budget semantics differ and the public D.10 penalty is unspecified. A single cause of the length gap is unconfirmed.
5. Hosted open Judges can lower API costs. Provider, reasoning and retries change latency and coverage. Report actual successful judgments per dollar and hour.

### 8.2 Open claims

- Whether HumanLM generally harms true psychological state inference.
- Whether the historical actor failed to use state rewards.
- Whether longer outputs are always rewarded or one cause explains the full gap.
- The author's exact penalty or use of stricter or 48-token settings.
- Equivalence of the Judges and general gains from thinking.
- Exact blog reproduction, test gains inferred from validation, or changed behavior of weights after an input fix.
- Confirmed gains from B/C/N/D, P0 or RQ3 at the December 2 snapshot. A reuses an existing endpoint.

### 8.3 A and the planned Judges

A uses frozen released H with persona and context and no explicit state input. It reports R .197060, mean S .31322767, and separately scored D .25132067 on 500 examples. The prior 495-example matched S value was .31233434. Direct D is a diagnostic outside A's response input. [E14]

New work provisionally uses gpt-oss-120b on Crusoe BF16 with medium reasoning, T0, max 16,384 and the official rubric and parser. This is a cost-driven protocol. Historical GPT-5-mini and Haiku scores retain their original provenance. The four-candidate training comparison was pending.

The shared second-stage conditioning prompt was still under discussion and append_states was a prototype. Local engineering checks recorded 42 passes and one dependency skip. Prepared jobs did not constitute trained results.

### 8.4 Research questions and upstream precedents

RQ1 is descriptive. The then-planned A/B/C/N comparison uses frozen H predictions, a shared cache, an independent response learner and a matched N control, with held-out R as the main outcome. P0 length effects alone cannot establish quality changes.

Early code already supports state insertion following reward ≥.9 and inverse-reward sampling with response included. The proposed design emphasizes frozen predictors, explicit interfaces, independent optimization and a matched budget. Expert and D results were still pending.

The user reported that a TA considered documented unsuccessful experiments valid attempts and suggested open Judges if closed models were too expensive. This was informal feedback.

## 9. Historical report outline

- Joint R/S/D through 400, with identity caveat, in rq1_trajectories_0_400.png.
- Per-dimension S/D plus length and format, in rq1_six_dimensions_0_400.png and the state length table.
- Public Q/H paired comparisons with adjusted dimension results.
- Cross-Judge contrasts, communication, coverage and intervals, using common subsets.
- Settings, reward and gradient case studies, costs, repeat agreement, coverage and analysis versions.

This proposed outline dates to December 2. The historical plots are kept in their report archive. The evidence script only compiles existing summaries.

## 10. Evidence and reconstruction

From the research checkout, run .venv-local/bin/python scripts/build_final_report_evidence.py --historical <historical-RQ1-report-directory> --audit-root /home/ruich/workspace/repos/cs329h-reproduction-audit. This works offline.

The input hashes identify archived small aggregates and audits. Original records are held on the pod, HF and Modal.""")
    add(table(['ID','File','Bytes','SHA256'],[[x['id'],x['path'],x['bytes'],x['sha256']] for x in sources]))
    add("""The handoff is in HumanLM_Pod_Restart_20261129/HUMANLM_HANDOFF_FOR_PLANNING_20261129_ZH.md. Other historical evidence includes the longitudinal Judge audit, CPU gradient audit, D.10 penalty audit, public-endpoint report and open Judge calibration reports.

The historical HF archive is pinned to 42d9d4b321aacfb57ced2040f839d3fdd70f9bb0. Modal sources are /research/rq1-public-qh-20261130/v500, /research/open-judge-calibration-20261201 and /research/open-judge-thinking-20261201. The 235B matrix remains partial.

This historical report is rebuilt from cached evidence and produces no new scores. See the final manuscript for its analysis scope and disclosures.""")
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
