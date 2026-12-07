"""Bounded RAM-only reader for one fixed private historical metadata archive."""
import bisect,collections,hashlib,json,re,tarfile,urllib.request
from pathlib import Path
from humanlm_project.official_judge import group
REVISION='42d9d4b321aacfb57ced2040f839d3fdd70f9bb0'
NAME='completed_training_parent276_metadata.tar.gz'
class CountingReader:
    def __init__(self,stream):self.stream=stream;self.count=0;self.h=hashlib.sha256()
    def read(self,n=-1):
        if n<0 or n>1024**2:n=1024**2
        data=self.stream.read(n);self.count+=len(data)
        if self.count>155*1024**2:raise RuntimeError('Compressed archive size cap exceeded')
        self.h.update(data);return data

def load_archive(env_file,*,include_prompts=False):
    token=None
    for line in Path(env_file).read_text().splitlines():
        k,sep,v=line.strip().removeprefix('export ').partition('=')
        if sep and k=='HF_TOKEN':token=v.strip().strip('"').strip("'")
    if not token:raise RuntimeError('Project .env HF_TOKEN missing')
    base=f'https://huggingface.co/datasets/moziwang/cs329h-humanlm-research-archive/resolve/{REVISION}/'
    headers={'Authorization':'Bearer '+token}
    with urllib.request.urlopen(urllib.request.Request(base+'ARCHIVE_MANIFEST.json',headers=headers),timeout=30) as stream:expected=json.load(stream)['files'][NAME]
    records=[];metrics=[];counts=collections.Counter();failed=collections.Counter()
    with urllib.request.urlopen(urllib.request.Request(base+NAME,headers=headers),timeout=45) as remote:
        reader=CountingReader(remote)
        with tarfile.open(fileobj=reader,mode='r|gz') as archive:
            for member in archive:
                if not member.isfile():continue
                if member.name.endswith('/train_metrics.jsonl'):
                    if member.size>20*1024**2:raise RuntimeError('Metrics member too large')
                    metrics.extend(json.loads(line) for line in archive.extractfile(member) if line.strip());continue
                if '/judge_raw/' not in member.name or not member.name.endswith('.json'):continue
                if member.size>2*1024**2:raise RuntimeError('Raw member too large')
                entry=json.load(archive.extractfile(member));counts['judge_raw']+=1;prompt=entry.get('prompt','')
                match=re.search(r'<\|The Start of Generated (\w+)s\|>\n(\{.*?\})\n<\|The End of Generated',prompt,re.S)
                if not match:failed['not_group']+=1;continue
                task=match[1];texts=list(json.loads(match[2]).values())
                try:
                    parsed=group(entry['response']['choices'][0]['message']['content'],len(texts))
                    candidates=[{'text':text,'score':score['score']} for text,score in zip(texts,parsed)]
                    created=float(entry['response']['created'])
                    records.append({'id':Path(member.name).stem,'task':task,'created':created,'mtime':float(member.mtime),'prompt_hash':hashlib.sha256(prompt.encode()).hexdigest(),'candidates':candidates,**({'prompt':prompt,'baseline_model':entry['response'].get('model'),'baseline_provider':entry['response'].get('provider')} if include_prompts else {})})
                except Exception as exc:failed[type(exc).__name__]+=1
        while reader.read(1024**2):pass
    if reader.count!=expected['bytes'] or reader.h.hexdigest()!=expected['sha256']:raise RuntimeError('Historical archive integrity mismatch')
    metrics.sort(key=lambda x:x['unix_time']);ends=[x['unix_time'] for x in metrics]
    if not ends:raise RuntimeError('No step timing metadata')
    for record in records:
        index=bisect.bisect_left(ends,record['created']);record['step']=metrics[index]['global_step'] if index<len(metrics) else None
    unique=[];seen=set()
    for record in sorted(records,key=lambda g:(g['created'],g['mtime'],g['id'])):
        key=(record['step'],record['prompt_hash'])
        if key not in seen:unique.append(record);seen.add(key)
    provenance={'archive_revision':REVISION,'archive':NAME,'archive_bytes':reader.count,'archive_sha256':reader.h.hexdigest(),
                'counts':dict(counts),'parse_exclusions':dict(failed),'successfully_parsed_attempts':len(records),
                'unique_step_prompt_groups':len(unique),'mapping':{'mapping_is_approximate':True,'unique_steps':len(set(x['global_step'] for x in metrics)),'first_successful_same_step_prompt_excluded':len(records)-len(unique)}}
    return unique,provenance,records
