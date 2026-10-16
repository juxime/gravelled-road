#!/usr/bin/env python3
"""Bounded paired PPO trials, with immutable inputs and no league mutation."""
import argparse
import configparser
import json
import os
from pathlib import Path
import resource
import shutil
import subprocess
import time

ROOT=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--state',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--cpus',required=True)
    parser.add_argument('--updates',type=int,default=6)
    parser.add_argument('--cache',action='store_true')
    args=parser.parse_args();folder=args.output.resolve();folder.mkdir(parents=True,exist_ok=True)
    state=json.loads((args.state/'registry.json').read_text());engine=state['engine_opponent']
    worker_path=args.state/'workers/reconstruction/worker.json'
    deadline=time.monotonic()+180
    while True:
        worker=json.loads(worker_path.read_text())
        if worker['status']=='stopped':break
        if time.monotonic()>deadline:raise RuntimeError('Reconstruction has not reached its safe checkpoint')
        time.sleep(1)
    weights=folder/'start.bin';shutil.copyfile(worker['latest_weights'],weights)
    shutil.copyfile(worker['latest_weights']+'.recon',str(weights)+'.recon')
    archived=next(b for b in reversed(state['archive']) if b.get('slot',b.get('method'))=='reconstruction')
    pool=configparser.ConfigParser(interpolation=None);pool.read(args.state/'training_pool.ini')
    pool['opponent.slot8']={'weights':archived['weights'],'bot_id':archived['id'],'method':'sparring_frozen'}
    with (folder/'pool.ini').open('w') as stream:pool.write(stream)
    active=json.loads((args.state/'workers/reconstruction/active.json').read_text())['command']
    base={a[2:].split('=',1)[0]:a.split('=',1)[1] for a in active if a.startswith('--')}
    base.update({'base.load_model_path':str(weights),'base.checkpoint_interval':0,
        'selfplay.checkpoint_callback':'None','selfplay.external_pool':str(folder/'pool.ini'),
        'train.total_timesteps':str(args.updates*131072),'env.bot_policy':3,
        'env.engine_move_probability':engine['move_probability'],'env.engine_skill':engine['skill']})
    env=dict(os.environ,DARKCHESS_ENGINE=engine['engine'],DARKCHESS_ENGINE_DEPTH=str(engine['depth']),
        DARKCHESS_ENGINE_NODES=str(engine['nodes']),DARKCHESS_ENGINE_SKILL=str(engine['skill']),
        DARKCHESS_ENGINE_CACHE=str(int(args.cache)),OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1')
    env.pop('DARKCHESS_ENGINE_CURRICULUM_FILE',None)
    results=[]
    for name,share,opening in [('frozen_before',0,0),('mixed_twenty',.2,0),('eighty_ten_ten',.2,.1),('frozen_after',0,0)]:
        trial=folder/name;trial.mkdir(exist_ok=True)
        options={**base,'base.run_id':name,'base.log_dir':str(trial),'base.checkpoint_dir':str(trial/'checkpoints'),
            'base.metrics_jsonl':str(trial/'metrics.jsonl'),'env.random_opponent_percent':share,
            'env.engine_neural_fallback':int(share>0),'vec.num_policies':10 if share else 9,
            'vec.engine_sparring_share':share,'vec.engine_opening_share':opening}
        command=['taskset','-c',args.cpus,str(ROOT/'build/puffer_darkchess_engine'),'train',
            *['--'+k+'='+str(v) for k,v in options.items()]]
        (trial/'command.json').write_text(json.dumps(command,indent=2)+'\n')
        cpu=resource.getrusage(resource.RUSAGE_CHILDREN);began=time.monotonic()
        with (trial/'output.log').open('w') as output:
            subprocess.run(command,cwd=ROOT,env=env,stdout=output,stderr=subprocess.STDOUT,check=True,timeout=180)
        wall=time.monotonic()-began;after=resource.getrusage(resource.RUSAGE_CHILDREN)
        metrics=json.loads((trial/'metrics.jsonl').read_text().splitlines()[-1])['metrics']
        if metrics.get('env/invalids',0) or metrics.get('env/engine_errors_per_move',0):raise RuntimeError('Opponent errors')
        row=dict(name=name,wall_seconds=wall,environment_steps_per_second=metrics['agent_steps']/2/metrics['uptime'],
            cpu_percent=100*(after.ru_utime+after.ru_stime-cpu.ru_utime-cpu.ru_stime)/wall,metrics=metrics)
        results.append(row);print(json.dumps({k:v for k,v in row.items() if k!='metrics'}),flush=True)
        (folder/'results.json').write_text(json.dumps(dict(results=results,starting_checkpoint=worker['latest_weights'],
            foundation=archived['id'],pool=state['pool'],definition='Environment steps count plies, actor steps / 2'),indent=2)+'\n')


if __name__=='__main__':main()
