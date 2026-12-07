"""Restore missing console scripts from pinned Python package metadata, within /workspace only."""
import importlib.metadata as meta,json,sys
from pathlib import Path
prefix=Path(sys.executable).parent
if not str(prefix).startswith('/workspace/'):raise RuntimeError('Workspace environment only')
written=[]
for package in ['ray','torch','vllm']:
 for entry in meta.distribution(package).entry_points:
  if entry.group!='console_scripts':continue
  path=prefix/entry.name
  if path.exists():continue
  module,attr=entry.value.split(':',1);attr=attr.split(' [',1)[0]
  code='#!'+sys.executable+'\nimport importlib,sys\nobj=importlib.import_module('+repr(module)+')\n'
  for name in attr.split('.'):code+='obj=getattr(obj,'+repr(name)+')\n'
  code+='if __name__=="__main__":sys.exit(obj())\n'
  path.write_text(code);path.chmod(0o755);written.append(entry.name)
print(json.dumps({'restored_console_scripts':written,'package_versions_changed':False}))
