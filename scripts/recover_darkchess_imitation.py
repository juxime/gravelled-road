#!/usr/bin/env python3
"""Matched, bounded PPO continuation of original and offline-pretrained copies."""
import argparse
import configparser
import json
import os
from pathlib import Path
import random
import shutil
import signal
import subprocess
import time

from evaluate_darkchess_paragons import atomic_json, digest
import darkchess_checkpoint_league as league


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', type=Path, required=True)
    parser.add_argument('--ppo-protocol', type=Path, required=True)
    parser.add_argument('--trainer', type=Path, required=True)
    parser.add_argument('--ppo-root', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=4194304)
    parser.add_argument('--max-seconds', type=float, default=720)
    args = parser.parse_args()
    if args.steps <= 0 or args.steps % 131072:
        raise ValueError('Recovery budgets must contain full 2048-agent, 64-step rollouts')
    exp = args.experiment.resolve()
    folder = exp/'recovery'
    folder.mkdir(exist_ok=True)
    source = json.loads(args.ppo_protocol.read_text())
    starts = json.loads((exp/'inputs/starts.json').read_text())
    trainer = folder/'trainer'
    if not trainer.exists():
        shutil.copyfile(args.trainer,trainer)
        trainer.chmod(0o555)
    trials = [(method, phase) for method in ('baseline','reconstruction') for phase in ('control','pretrained')]
    random.Random(73).shuffle(trials)
    pinned = {str(trainer):digest(trainer),str(args.ppo_root.resolve()/'config/default.ini'):digest(args.ppo_root/'config/default.ini'),
              str(args.ppo_root.resolve()/'config/darkchess.ini'):digest(args.ppo_root/'config/darkchess.ini')}
    for bot in source['opponents']:
        if digest(bot['weights']) != bot['sha256']:
            raise ValueError('Fixed opponent changed')
        pinned[bot['weights']] = bot['sha256']
    training_pool = args.ppo_protocol.resolve().parent/'training_pool.ini'
    evaluation_pool = args.ppo_protocol.resolve().parent/'evaluation_pool.ini'
    pinned[str(training_pool)] = digest(training_pool)
    pinned[str(evaluation_pool)] = digest(evaluation_pool)
    for method in starts:
        for path in (Path(starts[method]['weights']),exp/method/'best.bin'):
            pinned[str(path)] = digest(path)
            if Path(str(path)+'.recon').exists():
                pinned[str(path)+'.recon'] = digest(str(path)+'.recon')
    protocol = dict(steps_per_arm=args.steps,learning_rate=.0006,seed=73,trial_order=trials,
        evaluation_seed=20271015,games_per_opponent=256,pool_id=source['pool_id'],starts=starts,
        pinned_files=pinned,maximum_seconds=args.max_seconds,opponents=source['opponents'],
        reconstruction_lambda=.1,branching=False,no_random_opponents=True,no_promotions=True)
    if (folder/'protocol.json').exists():
        old=json.loads((folder/'protocol.json').read_text())
        if old != json.loads(json.dumps(protocol)):
            raise ValueError('Recovery protocol changed')
    else:
        atomic_json(folder/'protocol.json',protocol)
    results_path=folder/'results.json'
    results=json.loads(results_path.read_text()) if results_path.exists() else dict(trials=[],used_seconds=0)
    began=time.monotonic()
    deadline=began+args.max_seconds-results['used_seconds']
    environment=dict(os.environ,OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    environment['PATH']=str(Path('/orcd/home/002/jumeng/gravel-road/.venv/bin'))+os.pathsep+environment['PATH']

    def execute(command,output):
        remaining=deadline-time.monotonic()
        if remaining<=0:raise TimeoutError('Recovery compute cap reached')
        with output.open('w') as stream:
            process=subprocess.Popen(command,cwd=args.ppo_root,env=environment,stdout=stream,
                                     stderr=subprocess.STDOUT,start_new_session=True)
            try:
                if process.wait(timeout=remaining):raise RuntimeError('Native command failed: '+str(output))
            finally:
                if process.poll() is None:
                    os.killpg(process.pid,signal.SIGKILL);process.wait()

    try:
        for method,phase in trials:
            if any(r['method']==method and r['phase']==phase for r in results['trials']):continue
            for path,sha in pinned.items():
                if digest(path)!=sha:raise ValueError('Pinned recovery input changed: '+path)
            run_id=f'{method}_{phase}'
            options=dict(source['training'][method])
            weights=starts[method]['weights'] if phase=='control' else str(exp/method/'best.bin')
            options.update({'base.run_id':run_id,'base.load_model_path':weights,'base.log_dir':str(folder/'training'),
                'base.checkpoint_dir':str(folder/'checkpoints'),'base.metrics_jsonl':str(folder/(run_id+'.metrics.jsonl')),
                'base.checkpoint_interval':0,'train.total_timesteps':args.steps,'train.learning_rate':.0006,
                'train.entropy_schedule':'power_law','train.beta_epoch_offset':starts[method]['entropy_epoch'],
                'selfplay.external_pool':str(training_pool),'auxiliary.head_load':'required' if method=='reconstruction' else 'auto'})
            command=[str(trainer),'train']+[f'--{k}={v}' for k,v in options.items()]
            atomic_json(folder/(run_id+'.command.json'),command)
            atomic_json(folder/'status.json',dict(state='training',method=method,phase=phase,completed=len(results['trials'])))
            started=time.monotonic()
            execute(command,folder/(run_id+'.out'))
            trained_seconds=time.monotonic()-started
            config=configparser.ConfigParser(interpolation=None)
            config.read(folder/'training/darkchess'/(run_id+'.ini'))
            metrics={k:float(v) for k,v in config['metrics'].items()}
            if metrics['agent_steps']!=args.steps:raise ValueError('Recovery budgets differ')
            checkpoint=folder/'checkpoints/darkchess'/run_id/f'{args.steps:016d}.bin'
            output=folder/(run_id+'.evaluation.json')
            atomic_json(folder/'status.json',dict(state='evaluating',method=method,phase=phase,completed=len(results['trials'])))
            execute([source['evaluator'],str(checkpoint),'512','4',str(evaluation_pool),'256','20271015','2',str(output)],
                    folder/(run_id+'.evaluation.out'))
            report=json.loads(output.read_text());league.passes(report)
            if report['league_id']!=source['pool_id'] or report['games_per_opponent']!=256:
                raise ValueError('Recovery evaluation pool changed')
            n=256*len(report['opponents'])
            row=dict(method=method,phase=phase,weights=str(checkpoint),sha256=digest(checkpoint),steps=args.steps,
                win_rate=sum(r['wins'] for r in report['opponents'])/n,
                white_win_rate=2*sum(r['white'][0] for r in report['opponents'])/n,
                black_win_rate=2*sum(r['black'][0] for r in report['opponents'])/n,
                training_seconds=trained_seconds,metrics=metrics)
            results['trials'].append(row)
            results['used_seconds']+=time.monotonic()-started
            atomic_json(results_path,results)
            print(json.dumps({k:row[k] for k in ('method','phase','win_rate','white_win_rate','black_win_rate','training_seconds')}),flush=True)
        atomic_json(folder/'status.json',dict(state='complete',completed=len(results['trials']),elapsed_seconds=results['used_seconds']))
    except BaseException as error:
        atomic_json(folder/'status.json',dict(state='stopped',error=str(error),completed=len(results['trials'])))
        raise


if __name__=='__main__':main()
