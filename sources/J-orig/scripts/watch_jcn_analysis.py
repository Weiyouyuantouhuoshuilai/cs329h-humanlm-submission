import time,subprocess,sys
from pathlib import Path
from jcn_common import CTL,DATA
seen={};pending=False;p=None
while True:
 paths=list((DATA/'evaluations').glob('*/generation_result.json'))+list((DATA/'evaluations').glob('*/summary.json'))+list(Path('/workspace/humanlm-cache/research/evaluations').glob('*/generation_result.json'))+list(Path('/workspace/humanlm-cache/research/evaluations').glob('*/summary.json'))
 for path in paths:
  stamp=path.stat().st_mtime_ns
  if seen.get(str(path))!=stamp:seen[str(path)]=stamp;pending=True
 if pending and (p is None or p.poll() is not None):
  log=(CTL/'endpoint-analysis-generation-watch.log').open('a');p=subprocess.Popen([sys.executable,str(CTL/'analyze-jcn-endpoints.py')],stdout=log,stderr=subprocess.STDOUT);pending=False
 time.sleep(30)