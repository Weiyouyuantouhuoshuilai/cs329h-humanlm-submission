"""Reapply the recorded BYOK accounting hook when a resumed Ray cluster creates reward actors."""
import sys,time,socket,json,pathlib
import ray
from ray.util import list_named_actors
def install_local(actor):
    import sys
    sys.path.insert(0,'/workspace/jcn-control')
    from training_byok_live import install
    return install(actor)
port=int(sys.argv[1]);started=time.time();deadline=started+600
while time.time()<deadline:
    try:
        with socket.create_connection(('127.0.0.1',port),timeout=1):break
    except OSError:time.sleep(2)
ray.init(address='127.0.0.1:'+str(port),log_to_driver=False)
try:
    while time.time()<deadline:
        aa=[a for a in list_named_actors(all_namespaces=True) if a['name'].startswith('reward_loop_worker_')]
        if len(aa)>=8:
            rr=ray.get([ray.get_actor(a['name'],namespace=a['namespace']).__ray_call__.remote(install_local) for a in aa],timeout=45)
            pathlib.Path('/workspace/jcn-control/resumed-byok-actors-'+str(port)+'.json').write_text(json.dumps({'unix_time':time.time(),'workers':rr},indent=2));break
        time.sleep(3)
    else:raise RuntimeError('Reward actors did not appear for authorized transport activation')
finally:ray.shutdown()