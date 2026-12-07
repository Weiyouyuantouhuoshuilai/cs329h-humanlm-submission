"""Scoped fix for vLLM free-port races; algorithm/model settings unchanged."""
import hashlib,json
from pathlib import Path
p=Path('/workspace/pinned-image/vllm/vllm/utils/network_utils.py')
t=p.read_text();before=hashlib.sha256(t.encode()).hexdigest();needle='def _get_open_port() -> int:\n'
body='    # P0 scoped allocator: unique ports outside Linux ephemeral range.\n    allocator = os.environ.get("VLLM_PORT_ALLOCATOR_FILE")\n    if allocator:\n        import fcntl\n        from pathlib import Path\n        counter = Path(allocator)\n        counter.parent.mkdir(parents=True, exist_ok=True)\n        with counter.open("a+") as lock:\n            fcntl.flock(lock, fcntl.LOCK_EX)\n            lock.seek(0)\n            port = int(lock.read().strip() or "22000")\n            while port < 28000:\n                candidate = port\n                port += 1\n                lock.seek(0); lock.truncate(); lock.write(str(port)); lock.flush()\n                try:\n                    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:\n                        probe.bind(("", candidate))\n                    return candidate\n                except OSError:\n                    continue\n            raise RuntimeError("Scoped vLLM port allocation range exhausted")\n'
if 'VLLM_PORT_ALLOCATOR_FILE' not in t:
 low,high=map(int,Path('/proc/sys/net/ipv4/ip_local_port_range').read_text().split());assert low>=28000
 assert t.count(needle)==1;t=t.replace(needle,needle+body,1);compile(t,str(p),'exec');p.with_suffix('.py.before_p0_port_guard').write_text(p.read_text());p.write_text(t)
Path('/workspace/p0-control/vllm-port-patch.json').write_text(json.dumps({'path':str(p),'before_sha256':before,'after_sha256':hashlib.sha256(t.encode()).hexdigest(),'scope':'Only processes explicitly setting VLLM_PORT_ALLOCATOR_FILE; native already running unchanged','reason':'Repeated vLLM mp worker TCPStore EADDRINUSE on ephemeral ports','allocator_range':[22000,28000]},indent=2))
print('SCOPED_VLLM_PORT_PATCH_INSTALLED',flush=True)
