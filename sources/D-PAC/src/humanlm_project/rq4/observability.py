"""Read-only D-PAC diagnostics. No sampling, reward, or optimizer decisions."""
import math,re,statistics,hashlib,time
from collections import Counter,defaultdict
from pathlib import Path
from humanlm_project.io import digest,write_json

def _corr(x,y):
 if len(x)<2:return None
 mx,my=statistics.mean(x),statistics.mean(y)
 a=sum((v-mx)**2 for v in x);b=sum((v-my)**2 for v in y)
 return sum((v-mx)*(w-my) for v,w in zip(x,y))/math.sqrt(a*b) if a and b else None

def record_batch(run_dir,step,batch,pending,sampling_state,ids,report,tokenizer,response_limit,metrics):
 mask=batch.batch["response_mask"].bool()
 lengths=mask.sum(-1).detach().cpu().tolist()
 adv=batch.batch["advantages"].masked_fill(~mask,0)
 signed=(adv.sum(-1)/mask.sum(-1).clamp_min(1)).detach().cpu().tolist()
 absolute=(adv.abs().sum(-1)/mask.sum(-1).clamp_min(1)).detach().cpu().tolist()
 final=batch.batch["token_level_rewards"].masked_fill(~mask,0).sum(-1).detach().cpu().tolist()
 final_unmasked=batch.batch["token_level_rewards"].sum(-1).detach().cpu().tolist()
 raw=batch.batch.get("token_level_scores")
 raw_unmasked=raw.sum(-1).detach().cpu().tolist() if raw is not None else [None]*len(lengths)
 raw=raw.masked_fill(~mask,0).sum(-1).detach().cpu().tolist() if raw is not None else [None]*len(lengths)
 responses=batch.batch.get("responses")
 token_rows=responses.detach().cpu().tolist() if responses is not None else [None]*len(lengths)
 mask_rows=mask.detach().cpu().tolist()
 attention=batch.batch.get("attention_mask")
 attention_rows=attention[:,-responses.shape[-1]:].bool().detach().cpu().tolist() if attention is not None and responses is not None else [None]*len(lengths)
 rows=[];positions=Counter();groups=defaultdict(list)
 for i,(uid,info) in enumerate(zip(batch.non_tensor_batch["uid"],batch.non_tensor_batch["extra_info"],strict=True)):
  uid=str(uid);tokens=[t for t,m in zip(token_rows[i],mask_rows[i]) if m] if token_rows[i] is not None else None
  text=tokenizer.decode(tokens,skip_special_tokens=False,clean_up_tokenization_spaces=False) if tokenizer is not None and tokens is not None else None
  generated=[t for t,m in zip(token_rows[i],attention_rows[i]) if m] if token_rows[i] is not None and attention_rows[i] is not None else None
  generated_text=tokenizer.decode(generated,skip_special_tokens=False,clean_up_tokenization_spaces=False) if tokenizer is not None and generated is not None else None
  row={"group_key":uid,"sample_id":info["research_sample_id"],"task":info["state_name"],
   "candidate_index":positions[uid],"response_tokens":lengths[i],"raw_token_score":raw[i],
   "unmasked_raw_token_score":raw_unmasked[i],"unmasked_effective_reward":final_unmasked[i],
   "effective_reward":final[i],"signed_advantage_mean":signed[i],"abs_advantage_mean":absolute[i],
   "has_response_tokens":lengths[i]>0,"response_cap_proxy":lengths[i]>=response_limit if response_limit is not None else None,
   "response_token_ids":tokens,"full_response_tensor_ids":token_rows[i],"policy_response_mask":mask_rows[i],
   "response_attention_mask":attention_rows[i],"generated_token_ids":generated,"generated_response_text":generated_text,
   "raw_response":text,"raw_response_sha256":hashlib.sha256(text.encode()).hexdigest() if text is not None else None,
   "raw_words":len(re.findall(r"\S+",generated_text if generated_text is not None else text)) if generated_text is not None or text is not None else None}
  positions[uid]+=1;rows.append(row);groups[uid].append(row)
 quotas={arm:r["planned"] for arm,r in report.items()};total=sum(quotas.values())
 fractions={arm:n/total for arm,n in quotas.items()}
 entropy=-sum(p*math.log(p) for p in fractions.values() if p)
 summaries={}
 for arm in report:
  rr=[r for r in rows if r["task"]==arm];gg=[g for g in groups.values() if g[0]["task"]==arm]
  if not rr:continue
  words=[r for r in rr if r["raw_words"] is not None]
  summaries[arm]={"rollouts":len(rr),"groups":len(gg),
   "tokens_mean":statistics.mean(r["response_tokens"] for r in rr),
   "raw_words_mean":statistics.mean(r["raw_words"] for r in words) if words else None,
   "effective_reward_std":statistics.pstdev(r["effective_reward"] for r in rr),
   "zero_reward_rate":sum(r["effective_reward"]==0 for r in rr)/len(rr),
   "zero_variance_group_rate":sum(len({r["effective_reward"] for r in g})==1 for g in gg)/len(gg),
   "response_cap_proxy_rate":sum(r["response_cap_proxy"] is True for r in rr)/len(rr) if response_limit is not None else None,
   "reward_token_pearson":_corr([r["response_tokens"] for r in rr],[r["effective_reward"] for r in rr]),
   "reward_raw_word_pearson":_corr([r["raw_words"] for r in words],[r["effective_reward"] for r in words])}
  for key,value in summaries[arm].items():
   if value is not None:metrics[f"pac_diag/{arm}/{key}"]=value
 for key,value in {"allocation_entropy":entropy,"normalized_entropy":entropy/math.log(len(report)),
   "max_allocation_fraction":max(fractions.values()),"allocation_l1_from_uniform":sum(abs(p-1/len(report)) for p in fractions.values())}.items():
  metrics["pac_diag/"+key]=value
 planned=[{"dataset_index":i,"sample_id":ids[i%len(ids)],"task":sampling_state.arm(i)} for i in pending]
 data={"schema":1,"recorded_unix":time.time(),"global_step":step,"phase":"matched_uniform_prefix" if step<=50 else "adaptive",
  "planned_batch":planned,"planned_batch_sha256":digest(planned),"allocation":quotas,"allocation_fractions":fractions,
  "allocation_entropy":entropy,"normalized_allocation_entropy":entropy/math.log(len(report)),
  "thompson_draws":sampling_state.controller.last_draws if step>50 else [],
  "tasks":report,"trajectory_rows":rows,"group_summary":summaries,
  "post_commit_queue_cursors":dict(sampling_state.cursors),
  "remaining_per_task":{arm:len(q)-sampling_state.cursors[arm] for arm,q in sampling_state.queues.items()},
  "definitions":{"observed":"PAC groups with all four nonempty response masks; not Judge-parse validity",
   "zero_reward":"legitimate numerical zero, never automatically a missing observation",
   "raw_token_score":"response-mask-selected raw score; its unmasked counterpart is retained separately",
   "abs_advantage":"mask-normalized trajectory absolute advantage; not gradient norm",
   "response_cap_proxy":"nonempty response token count reaches configured cap; exact finish reason unavailable",
   "raw_words":"whitespace words in attention-selected generated text when available, otherwise policy-mask text; includes tags",
   "raw_response":"policy-mask-selected text; full tensors plus policy/attention masks and generated text are retained separately",
   "sampling_frequency":"realized quota; not an exact marginal Thompson probability",
   "candidate_index":"observed row order within UID after balancing; not original vLLM sampling ordinal"},
  "new_model_or_Judge_calls":0}
 target=Path(run_dir)/"pac_diagnostics"/f"{step:04d}.json"
 if target.exists():
  replay=target.parent/"replayed";replay.mkdir(exist_ok=True)
  target.rename(replay/f"{step:04d}.{time.time_ns()}.json")
 write_json(target,data)
