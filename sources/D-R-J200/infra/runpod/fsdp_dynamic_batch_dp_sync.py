"""Apply the two-call FSDP dynamic microbatch synchronization fix to a private runtime."""
import argparse,pathlib,json,hashlib
def apply(runtime):
 r=pathlib.Path(runtime)
 if r.is_symlink():raise ValueError('Use an independent runtime copy; do not patch a shared live symlink')
 p=r/'verl/workers/actor/dp_actor.py';before=p.read_bytes();text=before.decode()
 pairs=[('prepare_dynamic_batch(data, max_token_len=max_token_len)','prepare_dynamic_batch(data, max_token_len=max_token_len, dp_group=torch.distributed.group.WORLD)'),('prepare_dynamic_batch(mini_batch, max_token_len=max_token_len)','prepare_dynamic_batch(mini_batch, max_token_len=max_token_len, dp_group=torch.distributed.group.WORLD)')]
 if all(new in text for old,new in pairs):return {'already_applied':True}
 for old,new in pairs:
  if text.count(old)!=1:raise ValueError('Pinned VERL dynamic-batch call site changed')
  text=text.replace(old,new,1)
 compile(text,str(p),'exec');p.write_text(text)
 receipt={'scope':'validated TP1/SP1 pure FSDP data parallel workers','before_sha256':hashlib.sha256(before).hexdigest(),'after_sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'changed_calls':2,'batch_group_lr_reward_unchanged':True}
 path=r/'project_overlay.json';overlay=json.loads(path.read_text());overlay['patched_sha256']['verl/workers/actor/dp_actor.py']=receipt['after_sha256'];overlay['fsdp_dynamic_batch_dp_sync_patch']=receipt;path.write_text(json.dumps(overlay,indent=2))
 return receipt
if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('runtime');args=parser.parse_args();print(json.dumps(apply(args.runtime),indent=2))
