"""Verify and copy the optional frozen weights/caches into experiment workdirs."""
from pathlib import Path
import argparse,json,hashlib,shutil
ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('--source',type=Path,default=ROOT/'assets');p.add_argument('--verify-only',action='store_true');a=p.parse_args()
for entry in json.loads((ROOT/'provenance/assets.json').read_text()):
 source=a.source/entry['path'];dest=ROOT/'experiments'/entry['path']
 if not source.is_file():raise SystemExit(f'Missing asset {source}; use the full asset bundle or retrain with scripts/pipeline.py.')
 h=hashlib.sha256()
 with source.open('rb') as f:
  for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
 if h.hexdigest()!=entry['sha256']:raise SystemExit(f'Checksum mismatch: {source}')
 if not a.verify_only:
  dest.parent.mkdir(parents=True,exist_ok=True)
  if dest.exists():
   dh=hashlib.sha256()
   with dest.open('rb') as f:
    for chunk in iter(lambda:f.read(8*1024*1024),b''):dh.update(chunk)
   if dh.hexdigest()!=entry['sha256']:raise SystemExit(f'Existing destination differs: {dest}; preserve it and use a fresh checkout.')
  else:shutil.copy2(source,dest)
 print('Verified',entry['path'])
