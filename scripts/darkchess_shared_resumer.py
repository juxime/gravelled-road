#!/usr/bin/env python3
"""Resume the three learners inside an existing GPU allocation after requeues."""
import argparse
import os
from pathlib import Path
import subprocess
import time

ROOT=Path(__file__).resolve().parents[1]


def training_step_command(allocation,state):
    return ['srun','--jobid='+allocation,'--overlap','--ntasks=1',
            '--cpus-per-task=8','--cpu-bind=none','--mem=32G','--gres=gpu:1','bash',
            str(ROOT/'scripts/darkchess_shared_group.sh'),str(state.resolve())]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--allocation',required=True)
    p.add_argument('--state',type=Path,required=True)
    args=p.parse_args();failures=0;previous=None
    while not (args.state/'STOP').exists():
        query=subprocess.run(['squeue','-j',args.allocation,'-h','-o','%T'],capture_output=True,text=True)
        state=query.stdout.strip()
        if state!=previous:print('GPU allocation '+args.allocation+': '+(state or 'finished'),flush=True);previous=state
        if not state:break
        if state!='RUNNING':time.sleep(15);continue
        environment={k:v for k,v in os.environ.items() if not k.startswith('SLURM_') or k=='SLURM_CONF'}
        environment.pop('CUDA_VISIBLE_DEVICES',None)
        command=training_step_command(args.allocation,args.state)
        started=time.monotonic()
        result=subprocess.run(command,cwd=ROOT,env=environment)
        if result.returncode==0:break
        if time.monotonic()-started>60:failures=0
        failures+=1
        if failures>=5:raise RuntimeError('Repeated training-step failures; inspect worker logs')
        time.sleep(15)


if __name__=='__main__':main()
