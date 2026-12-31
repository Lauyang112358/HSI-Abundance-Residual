"""Install the pinned upstream files. Never replace a modified local file."""
import argparse
from pathlib import Path
import json
import hashlib
import os
import subprocess
import tempfile
import urllib.request
import shutil
import sys

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
cfg=json.loads(Path('paper_assets/external.json').read_text('utf8'))
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--verify',action='store_true')
parser.add_argument('--eval',action='store_true',help='Also prepare independent evaluation weights')
args=parser.parse_args()

def digest(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

if cfg.get('repo'):
    source=Path(cfg['source'])
    if not source.exists() and not args.verify:
        source.parent.mkdir(parents=True,exist_ok=True)
        subprocess.run(['git','clone','--no-checkout','https://github.com/'+cfg['repo']+'.git',str(source)],check=True)
        subprocess.run(['git','-C',str(source),'checkout','--detach',cfg['commit']],check=True)
        if cfg['repo'].lower()=='mvrl/terradit':
            subprocess.run(['git','-C',str(source),'submodule','update','--init','--recursive'],check=True)
    if subprocess.check_output(['git','-C',str(source),'rev-parse','HEAD'],text=True).strip()!=cfg['commit']:
        raise RuntimeError('Check pinned source version for '+str(source))
for key,(url,expected) in cfg['files'].items():
    if '/eval_' in key and not args.eval:
        continue
    p=Path(key)
    if p.exists():
        if digest(p)!=expected: raise ValueError('File differs: '+key)
        print('Verified',key)
        continue
    if args.verify:raise FileNotFoundError(p)
    p.parent.mkdir(parents=True,exist_ok=True)
    print('Downloading',key,flush=True)
    with tempfile.TemporaryDirectory(dir=p.parent) as td:
        tmp=Path(td)/p.name
        if url.startswith('https://drive.google.com/'):
            import gdown
            gdown.download(url,str(tmp),quiet=False)
        else:
            with urllib.request.urlopen(url,timeout=180) as src,tmp.open('wb') as target:
                shutil.copyfileobj(src,target)
        if not tmp.exists() or digest(tmp)!=expected:
            raise ValueError('Check the upstream revision or download manually from '+url)
        os.replace(tmp,p)
