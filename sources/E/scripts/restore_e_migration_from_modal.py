"""Restore the verified E1 migration handoff on a replacement RunPod host."""
import concurrent.futures
import hashlib
import json
import os
import sys
import tarfile
from pathlib import Path

from dotenv import dotenv_values
import modal

ROOT = Path(__file__).resolve().parents[1]
PREFIX = '/research/e-core200-h100-migration-20261204'

def sha256(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()

def main():
    if not ROOT.is_relative_to('/workspace') or os.environ.get('HUMANLM_COMPUTE_BACKEND') != 'runpod':
        raise RuntimeError('Run this on the replacement Pod only')
    credentials = dotenv_values(ROOT/'.env')
    for name in ('MODAL_TOKEN_ID', 'MODAL_TOKEN_SECRET'):
        os.environ[name] = credentials[name]
    volume = modal.Volume.from_name('cs329h-humanlm-training', create_if_missing=False, version=2)
    def read_json(path):
        return json.loads(b''.join(volume.read_file(path)))
    handoff = read_json(PREFIX+'/final_handoff.json')
    receipt = read_json(handoff['checkpoint_receipt'])
    if not handoff['final_handoff'] or receipt['step'] != handoff['checkpoint_step'] or receipt['world_size'] != 8:
        raise ValueError('Incomplete or incompatible native handoff')
    destination = Path('/workspace/e-h100-migration-restore')
    destination.mkdir(exist_ok=True)
    def copy(source, path, expected_sha, expected_size):
        if path.exists() and path.stat().st_size == expected_size and sha256(path) == expected_sha:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name+'.partial')
        checksum = hashlib.sha256()
        with temporary.open('wb') as output:
            for chunk in volume.read_file(source):
                output.write(chunk)
                checksum.update(chunk)
        if temporary.stat().st_size != expected_size or checksum.hexdigest() != expected_sha:
            raise RuntimeError(f'Transfer checksum differs: {path.name}')
        temporary.replace(path)
        print(f'Verified {path.name} ({expected_size:,} bytes)', flush=True)
    archive = destination/'metadata.tar.gz'
    checkpoint = f"global_step_{receipt['step']}"
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
        jobs = [pool.submit(copy, handoff['archive'], archive, handoff['sha256'], handoff['bytes'])]
        for name, entry in receipt['files'].items():
            rel = Path(name)
            if rel.is_absolute() or '..' in rel.parts:
                raise ValueError('Unsafe checkpoint member')
            jobs.append(pool.submit(copy, receipt['prefix']+'/'+checkpoint+'/'+name,
                                    destination/checkpoint/rel, entry['sha256'], entry['bytes']))
        for job in concurrent.futures.as_completed(jobs):
            job.result()
    metadata = destination/'metadata'
    if not metadata.exists():
        partial_metadata = destination/'metadata.partial'
        partial_metadata.mkdir(exist_ok=True)
        with tarfile.open(archive,'r:gz') as tar:
            tar.extractall(partial_metadata,filter='data')
        partial_metadata.rename(metadata)
    result = {'checkpoint': str(destination/checkpoint), 'handoff': handoff, 'receipt': receipt,
              'checkpoint_sha256_verified': True, 'metadata_sha256_verified': True}
    (destination/'restore_receipt.json').write_text(json.dumps(result, indent=2))
    print('E_HANDOFF_RESTORED', receipt['step'], flush=True)

if __name__ == '__main__':
    main()
