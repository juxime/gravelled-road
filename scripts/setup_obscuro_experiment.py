#!/usr/bin/env python3
"""Prepare a pinned, patched CPU-only opponent without touching live training."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

ROOT=Path(__file__).resolve().parents[1]
WORKSPACE=ROOT.parents[1]

def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def run(*args,**kwargs):return subprocess.run(args,check=True,**kwargs)

def main():
    config=json.loads((ROOT/'config/obscuro_experiment.json').read_text())
    source=WORKSPACE/'.deps/obscuro-chess';target=WORKSPACE/'.deps/obscuro-native'
    if not source.exists():
        run('git','clone','--no-checkout',config['upstream'],str(source))
        run('git','-C',str(source),'checkout','--detach',config['upstream_commit'])
        run('git','-C',str(source),'submodule','update','--init','--recursive')
    head=subprocess.check_output(['git','-C',str(source),'rev-parse','HEAD'],text=True).strip()
    search=subprocess.check_output(['git','-C',str(source/'vendor/obscuro'),'rev-parse','HEAD'],text=True).strip()
    if (head,search)!=(config['upstream_commit'],config['search_commit']):raise RuntimeError('Obscuro dependency pin mismatch')
    if not target.exists():
        shutil.copytree(source,target,ignore=shutil.ignore_patterns('.git','sf-cache.*'))
        run('patch','--batch','-p1','-i',str(ROOT/'patches/native-visibility.patch'),cwd=target)
    for name,expected in config['runtime_sha256'].items():
        if digest(target/name)!=expected:raise RuntimeError('Patched runtime changed: '+name)
    (ROOT/'build').mkdir(exist_ok=True)
    run('gcc','-std=c11','-O3','-shared','-fPIC','-D_POSIX_C_SOURCE=200809L','-I.','-Isrc',
        'scripts/misty_native_bridge.c','-lm','-lpthread','-o','build/misty_bridge.so.tmp',cwd=ROOT)
    (ROOT/'build/misty_bridge.so.tmp').replace(ROOT/'build/misty_bridge.so')
    print(json.dumps(dict(ready=True,upstream=head,search=search,runtime=str(target))))

if __name__=='__main__':main()
