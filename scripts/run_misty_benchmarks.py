#!/usr/bin/env python3
"""Run bounded PPO/latency trials; production registry/pool are read-only."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import statistics
import subprocess
import sys
import threading
import time

import psutil

ROOT=Path(__file__).resolve().parents[1]
WORKSPACE=ROOT.parents[1]
PYTHON=WORKSPACE/'.deps/misty-venv/bin/python'


def write(path,value):
    path.write_text(json.dumps(value,indent=2)+'\n')


def percentile(values,q=.95):
    if not values:return None
    values=sorted(values);return values[max(0,math.ceil(len(values)*q)-1)]


class CPU:
    """Sample only explicitly owned process trees, including Stockfish children."""
    def __init__(self):
        self.roots=[];self.values={};self.done=threading.Event()
        self.thread=threading.Thread(target=self.loop,daemon=True);self.thread.start()

    def add(self,process):self.roots.append(process.pid)

    def loop(self):
        while not self.done.wait(.05):
            for pid in self.roots[:]:
                try:
                    parent=psutil.Process(pid);processes=[parent,*parent.children(recursive=True)]
                except psutil.Error:continue
                for p in processes:
                    try:
                        times=p.cpu_times();key=(p.pid,p.create_time());value=times.user+times.system
                        self.values[key]=max(self.values.get(key,0),value)
                    except psutil.Error:pass

    def stop(self):
        self.done.set();self.thread.join();return sum(self.values.values())


def stop(process):
    if process is None:return
    try:os.killpg(process.pid,signal.SIGTERM)
    except ProcessLookupError:return
    try:process.wait(timeout=3)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid,signal.SIGKILL);process.wait()


def run(folder,config,controls_only=False):
    folder.mkdir(parents=True,exist_ok=True)
    shared=WORKSPACE/'experiments/shared-training-league/logs/shared_league'
    state=json.loads((shared/'registry.json').read_text());engine=state['engine_opponent']
    baseline=next(b for b in reversed(state['archive']) if b.get('slot',b.get('method'))=='baseline')
    if controls_only:
        saved=json.loads((folder/'inputs.json').read_text())
        baseline=saved['baseline'];engine={**engine,**saved['engine']};state['pool']=saved['frozen_pool']
    pool=folder/'pool.ini'
    if not controls_only:pool.write_bytes((shared/'training_pool.ini').read_bytes())
    if not controls_only:write(folder/'inputs.json',dict(config=config,engine={k:engine.get(k) for k in
        ('engine','engine_sha256','share','move_probability','depth','nodes','skill')},baseline=baseline,
        frozen_pool=state['pool'],hardware=dict(host=os.uname().nodename,allocation=os.environ.get('SLURM_JOB_ID'),
            ppo_cpu_affinity=[11,59],misty_cpu_affinity=[20,68]),
        definition='Logged actor steps count both seats. Environment steps are actor steps / 2.'))
    env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',
        RAYON_NUM_THREADS='1',FOW_REQUIRE_RUST='1',DARKCHESS_ENGINE=engine['engine'],
        DARKCHESS_ENGINE_DEPTH=str(engine['depth']),DARKCHESS_ENGINE_NODES=str(engine['nodes']),
        DARKCHESS_ENGINE_SKILL=str(engine['skill']))
    env.pop('DARKCHESS_ENGINE_CURRICULUM_FILE',None)
    common={
        'base.load_model_path':baseline['weights'],'base.async':0,'base.reset_every_horizon':0,
        'base.cudagraphs':0,'base.eval_episodes':0,'base.checkpoint_interval':0,'base.seed':config['seed'],
        'env.num_agents':2,'env.num_bots':0,'env.bot_policy':3,'env.max_plies':10000,
        'env.random_opponent_percent':0,'env.learner_black_percent':.5,'env.visible_king_safety':0,
        'env.engine_move_probability':engine['move_probability'],'env.engine_skill':engine['skill'],
        'vec.total_agents':config['ppo_total_agents'],'vec.num_buffers':1,'vec.num_threads':1,
        'vec.num_policies':9,'vec.hist_policy_percent':1,'vec.league_layout':1,'vec.misty_lanes':0,
        'policy.hidden_size':512,'policy.num_layers':4,'train.gpus':1,
        'train.horizon':config['ppo_horizon'],'train.minibatch_size':config['ppo_minibatch_size'],
        'train.total_timesteps':config['ppo_total_agents']*config['ppo_horizon'],
        'train.learning_rate':.0006,'train.anneal_lr':0,'train.gamma':1,'train.gae_lambda':.95,
        'train.entropy_schedule':'power_law','train.beta0':.02,'train.beta_alpha':.5,
        'train.beta_epoch_offset':baseline['entropy_schedule_epoch'],
        'auxiliary.board_reconstruction':0,'train.reconstruction_lambda':0,'branching.enabled':0,
        'selfplay.enabled':1,'selfplay.external_pool':pool,'selfplay.opp_timeout_steps':0,
        'selfplay.eval_bot_games':0,'selfplay.eval_games':0,'selfplay.eval_league_games':0,
        'selfplay.eval_paragon_games':0,'selfplay.checkpoint_callback':'None','teacher.enabled':0}
    cases=[('frozen_before','frozen',None),('current_stockfish','stockfish',None),
        ('frozen_after_stockfish','frozen',None),('pure_stockfish','pure_stockfish',None)]
    for budget in config['search_budgets_seconds']:cases.append(('sync_'+str(budget),'sync',budget))
    cases.append(('frozen_before_async','frozen',None))
    for budget in config['search_budgets_seconds']:cases.append(('async_'+str(budget),'async',budget))
    cases.append(('frozen_final','frozen',None))
    if controls_only:cases=[('frozen_matched_async_1','frozen',None),('frozen_matched_async_2','frozen',None)]
    results=json.loads((folder/'results.json').read_text())['results'] if controls_only else []
    for index,(name,kind,budget) in enumerate(cases):
        directory=folder/name;directory.mkdir(exist_ok=True)
        server=collector=process=None;monitor=CPU();socket_path=Path(f'/tmp/dc-misty-{os.getpid()}-{index}.sock')
        case_started=time.monotonic();row=dict(name=name,kind=kind,budget=budget)
        print(json.dumps(dict(started=name,at=time.time())),flush=True)
        options=dict(common,**{'base.run_id':name,'base.log_dir':directory,
            'base.checkpoint_dir':directory/'checkpoints','base.metrics_jsonl':directory/'metrics.jsonl'})
        if name in ('frozen_before_async','frozen_final') or name.startswith('frozen_matched_async_'):
            options['train.total_timesteps']=6*common['train.total_timesteps']
        case_env=dict(env,DARKCHESS_OPPONENT_LATENCY_PREFIX=str(directory/'opponent-latency'))
        try:
            if kind in ('sync','async'):
                command=['taskset','-c','20,68',str(PYTHON),'-u',str(ROOT/'scripts/darkchess_misty_worker.py'),
                    '--socket',str(socket_path),'--stockfish',engine['engine'],'--budget',str(budget),
                    '--profile',config['profile'],'--belief-cap',str(config['rust_belief_cap']),
                    '--telemetry',str(directory/'misty.jsonl'),'--labels',str(directory/'labels.jsonl')]
                with (directory/'worker.out').open('w') as output:
                    server=subprocess.Popen(command,cwd=ROOT,env=env,stdout=output,stderr=subprocess.STDOUT,start_new_session=True)
                monitor.add(server)
                until=time.monotonic()+30
                while not socket_path.exists():
                    if server.poll() is not None or time.monotonic()>until:raise RuntimeError('Misty worker failed to start')
                    time.sleep(.05)
                case_env['DARKCHESS_MISTY_SOCKET']=str(socket_path)
            if kind=='sync':options['vec.misty_lanes']=config['synchronous_misty_lanes']
            elif kind=='stockfish':options['env.random_opponent_percent']=engine['share']
            elif kind=='pure_stockfish':
                options.update({'env.random_opponent_percent':1,'env.engine_move_probability':1})
            elif kind=='async':
                command=['taskset','-c','20,68',str(PYTHON),'-u',str(ROOT/'scripts/collect_misty_games.py'),
                    '--socket',str(socket_path),'--weights',baseline['weights'],'--seconds',str(config['async_seconds']),
                    '--output',str(directory/'collector.json')]
                with (directory/'collector.out').open('w') as output:
                    collector=subprocess.Popen(command,cwd=ROOT,env=env,stdout=output,stderr=subprocess.STDOUT,start_new_session=True)
                monitor.add(collector)
                options['train.total_timesteps']=6*common['train.total_timesteps']
            command=['taskset','-c','11,59',str(ROOT/'build/puffer_misty'),'train',
                *['--'+k+'='+str(v) for k,v in options.items()]]
            write(directory/'command.json',command)
            ppo_started=time.monotonic()
            with (directory/'ppo.out').open('w') as output:
                process=subprocess.Popen(command,cwd=ROOT,env=case_env,stdout=output,stderr=subprocess.STDOUT,start_new_session=True)
            monitor.add(process)
            code=process.wait(timeout=900);ppo_seconds=time.monotonic()-ppo_started
            if code:raise RuntimeError('PPO returned '+str(code))
            cpu=monitor.stop();monitor=None
            lines=[json.loads(line) for line in (directory/'metrics.jsonl').read_text().splitlines()]
            metrics=lines[-1]['metrics'];steps=metrics['agent_steps'];uptime=metrics['uptime']
            if metrics.get('env/invalids',0):raise RuntimeError('Invalid native actions')
            row.update(status='complete',actor_steps=steps,environment_steps=steps/2,
                ppo_wall_seconds=ppo_seconds,ppo_uptime_seconds=uptime,
                actor_steps_per_second=steps/uptime,environment_steps_per_second=steps/2/uptime,
                environment_steps_per_second_including_startup=steps/2/ppo_seconds,
                total_cpu_seconds=cpu,cpu_percent_one_core=100*cpu/ppo_seconds,
                metrics=metrics)
            if collector:
                code=collector.wait(timeout=max(60,config['async_seconds']+15))
                if code:raise RuntimeError('Independent collector returned '+str(code))
                row['collector']=json.loads((directory/'collector.json').read_text())
            if (directory/'misty.jsonl').exists():
                telemetry=[json.loads(line) for line in (directory/'misty.jsonl').read_text().splitlines()]
                failures=[r for r in telemetry if 'error' in r]
                if failures:raise RuntimeError('Misty failure: '+failures[0]['error'])
                times=[r['service_seconds'] for r in telemetry]
                row['misty']=dict(moves=len(times),mean_seconds=statistics.mean(times),p95_seconds=percentile(times),
                    mean_choose_seconds=statistics.mean(r['choose_seconds'] for r in telemetry),
                    mean_observe_seconds=statistics.mean(r['observe_seconds'] for r in telemetry),
                    max_belief=max(r['belief_size'] for r in telemetry),
                    capped_moves=sum(bool(r['belief_capped']) for r in telemetry),
                    generated_labels=len(times),rust=True)
            latencies=[]
            for path in directory.glob('opponent-latency-*.csv'):
                for line in path.read_text().splitlines():latencies.append(float(line.split(',')[1]))
            if latencies:row['blocking_opponent_latency']=dict(moves=len(latencies),
                mean_seconds=statistics.mean(latencies),p95_seconds=percentile(latencies))
        except Exception as error:
            row.update(status='failed',error=repr(error))
        finally:
            if monitor:monitor.stop()
            stop(process);stop(collector);stop(server);socket_path.unlink(missing_ok=True)
        row['case_wall_seconds']=time.monotonic()-case_started
        results.append(row);write(folder/'results.json',dict(results=results))
        print(json.dumps({k:v for k,v in row.items() if k!='metrics'}),flush=True)
        if row['status']=='failed':raise RuntimeError(row['error'])
    return results


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--folder',type=Path,required=True)
    p.add_argument('--config',type=Path,default=ROOT/'config/misty_experiment.json')
    p.add_argument('--controls-only',action='store_true');args=p.parse_args()
    run(args.folder.resolve(),json.loads(args.config.read_text()),args.controls_only)
