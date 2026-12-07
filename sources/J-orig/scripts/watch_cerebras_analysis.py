"""Run the reused paired analysis when an independent BYOK endpoint completes."""
import pathlib,time,subprocess,sys,json
C=pathlib.Path('/workspace/jcn-control');ROOT=pathlib.Path('/workspace/humanlm-cache/research/jcn-20261203/cerebras-evaluation')
seen={};pending=False;process=None
while True:
    for p in ROOT.glob('*/summary.json'):
        stamp=p.stat().st_mtime_ns
        if seen.get(str(p))!=stamp:seen[str(p)]=stamp;pending=True
    if pending and (process is None or process.poll() is not None):
        log=(C/'cerebras-analysis.log').open('a');process=subprocess.Popen([sys.executable,str(C/'analyze-cerebras-endpoints.py')],stdout=log,stderr=subprocess.STDOUT);pending=False
    if time.time()>json.loads((C/'stage.json').read_text())['deadline_unix'] and not pending and (process is None or process.poll() is not None):break
    time.sleep(20)