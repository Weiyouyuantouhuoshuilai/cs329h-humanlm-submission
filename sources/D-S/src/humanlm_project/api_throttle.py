"""Per-model shared rate gate for one execution host; learn explicit429 limits."""
import fcntl,json,os,re,time
from pathlib import Path
from .io import read_json,write_json
class RateLimitRejected(RuntimeError):
    status_code=429

def gate_path(out):return Path(os.environ.get('HUMANLM_API_RATE_STATE',str(Path(out)/'api_rate_state.json')))
def _change(path,fn):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        state=read_json(path) if path.exists() else {}
        result=fn(state);write_json(path,state);return result

def acquire(path,model,default_rpm=None,*,deadline=None):
    queued=time.monotonic()
    while True:
        now=time.time()
        if deadline is not None and now>=deadline:
            from .budget import BudgetExceeded
            raise BudgetExceeded('Rate gate reached authorized deadline')
        def update(state):
            item=state.setdefault(model,{'rpm':default_rpm or 0,'blocked_until':0,'requests':[]})
            item['requests']=[stamp for stamp in item['requests'] if now-stamp<60]
            wait=max(0,item.get('blocked_until',0)-now)
            spacing=float(os.environ.get('HUMANLM_API_MIN_INTERVAL_SECONDS','0'))
            wait=max(wait,item.get('last_sent_unix',0)+spacing-now)
            if item.get('rpm') and len(item['requests'])>=item['rpm']:
                wait=max(wait,60-(now-item['requests'][0])+.25)
            if wait<=0:
                item['requests'].append(now)
                item['last_sent_unix']=now
            return wait
        wait=_change(path,update)
        if wait<=0:return time.monotonic()-queued
        if deadline is not None and now+wait>=deadline:
            from .budget import BudgetExceeded
            raise BudgetExceeded('Rate wait exceeds authorized deadline')
        time.sleep(min(wait,2))

def reject(path,model,message,retry_after=None):
    match=re.search(r'limited to\s+(\d+)\s+requests per minute',message,re.I)
    limit=max(1,int(match.group(1))-2) if match else None
    try:delay=max(5,float(retry_after)) if retry_after is not None else 65
    except (ValueError,TypeError):delay=65
    def update(state):
        item=state.setdefault(model,{'rpm':0,'requests':[],'blocked_until':0})
        if limit:item['rpm']=limit
        item['blocked_until']=max(item.get('blocked_until',0),time.time()+delay)
    _change(path,update)
