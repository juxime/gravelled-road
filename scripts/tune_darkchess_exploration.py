#!/usr/bin/env python3
"""Bounded, isolated recurrent-PPO entropy comparison against frozen opponents."""
import argparse
import configparser
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import signal
import statistics
import subprocess
import time

ROOT=Path(__file__).resolve().parents[1]


def digest(path):
    value=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(1<<20),b''):value.update(chunk)
    return value.hexdigest()


def atomic(path,value):
    temporary=path.with_suffix('.tmp');temporary.write_text(json.dumps(value,indent=2)+'\n');temporary.replace(path)


def validate_outcomes(row,games):
    assert row.get('games',games)==games and row['invalids']==0
    assert row.get('engine_errors',0)==0
    totals=[row[k] for k in ('wins','draws','losses')]
    assert all(isinstance(v,int) and v>=0 for v in totals+row['white']+row['black'])
    assert sum(totals)==games and sum(row['white'])==sum(row['black'])==games//2
    assert totals==[row['white'][i]+row['black'][i] for i in range(3)]


def training_options(base,folder,start,steps,beta,trial,engine):
    options=dict(base)
    options.update({'base.run_id':trial,'base.load_model_path':start,
        'base.log_dir':str(folder/'training'),'base.checkpoint_dir':str(folder/'checkpoints'),
        'base.metrics_jsonl':str(folder/'metrics'/(trial+'.jsonl')),'base.checkpoint_interval':'0',
        'base.eval_episodes':'0','base.reset_every_horizon':'0',
        'train.total_timesteps':str(steps),'train.learning_rate':'.0009',
        'train.entropy_schedule':'constant','train.ent_coef':str(beta),'train.anneal_ent_coef':'0',
        'auxiliary.board_reconstruction':'1','auxiliary.head_load':'auto','train.reconstruction_lambda':'.1',
        'selfplay.external_pool':str(folder/'training_pool.ini'),
        'selfplay.checkpoint_callback':'None','selfplay.checkpoint_callback_state':'None',
        'selfplay.eval_bot_games':'0','selfplay.eval_games':'0',
        'selfplay.eval_league_games':'0','selfplay.eval_paragon_games':'0',
        'env.bot_policy':'3','env.random_opponent_percent':str(engine['share']),
        'env.engine_move_probability':str(engine['move_probability']),'env.engine_skill':str(engine['skill']),
        'env.engine_neural_fallback':'1','vec.num_policies':'10',
        'vec.engine_sparring_share':str(engine['share']),
        'vec.engine_opening_share':str(engine['opening_share']),
        'vec.engine_opening_moves':str(engine['opening_moves'])})
    return options


def prepare(state_folder,folder,steps):
    if folder.exists():raise ValueError('Use a new experiment output folder')
    assert not folder.is_relative_to(state_folder) and not state_folder.is_relative_to(folder)
    state=json.loads((state_folder/'registry.json').read_text())
    worker=json.loads((state_folder/'workers/reconstruction/worker.json').read_text())
    active=json.loads((state_folder/'workers/reconstruction/active.json').read_text())
    assert worker['learning_rate']==.0009 and worker['reconstruction_lambda']==.1
    assert steps>0 and steps%(state['total_agents']*64)==0
    engine=state['engine_opponent'];assert engine['share']==.25 and engine['opening_share']==.1 and engine['move_probability']==.4
    start=next(b for b in reversed(state['archive']) if b.get('method')=='reconstruction')
    byid={b['id']:b for b in state['archive']};folder.mkdir(parents=True)
    (folder/'metrics').mkdir();(folder/'runtime/config').mkdir(parents=True)
    pinned={}
    def copy(source,target,executable=False):
        source=Path(source);target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(source,target);target.chmod(0o555 if executable else 0o444)
        assert digest(source)==digest(target);pinned[str(target)]=digest(target)
        return str(target)
    initial=copy(start['weights'],folder/'inputs/start.bin')
    assert digest(initial)==start['sha256']
    copy(start['weights']+'.recon',folder/'inputs/start.bin.recon')
    opponents=[]
    for ident in state['pool']:
        bot=byid[ident];assert digest(bot['weights'])==bot['sha256']
        opponents.append(dict(id=ident,weights=copy(bot['weights'],folder/'inputs/opponents'/(ident+'.bin')),sha256=bot['sha256']))
    assert len(opponents)==8
    foundation=engine['foundation'];assert digest(foundation['weights'])==foundation['sha256']
    fallback=copy(foundation['weights'],folder/'inputs/foundation.bin')
    pool=configparser.ConfigParser(interpolation=None)
    for i,opponent in enumerate(opponents+[dict(id=foundation['id'],weights=fallback)]):
        pool[f'opponent.slot{i}']=dict(weights=opponent['weights'],bot_id=opponent['id'])
    with (folder/'training_pool.ini').open('w') as stream:pool.write(stream)
    pool_id=hashlib.sha256(json.dumps(opponents,sort_keys=True).encode()).hexdigest()
    pool=configparser.ConfigParser(interpolation=None);pool['league']=dict(id=pool_id,coefficient='.001',max_plies='10000')
    for opponent in opponents:
        pool['opponent.'+opponent['id']]=dict(weights=opponent['weights'],hidden_size='512',num_layers='4')
    with (folder/'evaluation_pool.ini').open('w') as stream:pool.write(stream)
    for name in ('training_pool.ini','evaluation_pool.ini'):
        (folder/name).chmod(0o444);pinned[str(folder/name)]=digest(folder/name)
    binaries={}
    for key,path in [('trainer',engine['trainer']),('engine',engine['engine']),('engine_evaluator',engine['evaluator']),('neural_evaluator',state['evaluator'])]:
        binaries[key]=copy(path,folder/'inputs/executables'/key,True)
    for name in ('default.ini','darkchess.ini'):
        copy(Path(worker['trainer']).resolve().parents[1]/'config'/name,folder/'runtime/config'/name)
    base={arg[2:].split('=',1)[0]:arg.split('=',1)[1] for arg in active['command'][2:]}
    beta=.02/math.sqrt(1+start['entropy_schedule_epoch']-1)
    arms=[dict(id='control',entropy_coefficient=beta),dict(id='exploration',entropy_coefficient=.001)]
    commands=[]
    for arm in arms:
        options=training_options(base,folder,initial,steps,arm['entropy_coefficient'],arm['id'],engine)
        commands.append(options)
        atomic(folder/(arm['id']+'-command.json'),[binaries['trainer'],'train']+[f'--{k}={v}' for k,v in options.items()])
    changed={k for k in commands[0] if commands[0][k]!=commands[1][k]}
    assert changed=={'train.ent_coef','base.run_id','base.metrics_jsonl'},changed
    protocol=dict(format=1,start_id=start['id'],start_sha256=start['sha256'],start_weights=initial,
        start_steps=start['worker_steps'],start_head_sha256=digest(initial+'.recon'),
        source_pool_version=state['version'],pool_id=pool_id,opponents=opponents,
        foundation_id=foundation['id'],foundation_weights=fallback,
        engine={k:engine[k] for k in ('share','opening_share','opening_moves','move_probability','skill','depth','nodes')},
        arms=arms,steps_per_arm=steps,learning_rate=.0009,reconstruction_lambda=.1,
        maximum_wall_seconds=600,evaluation_seeds=[17101731,17111839],engine_games_per_seed=512,
        neural_games_per_opponent=128,training_seed=int(base['base.seed']),binaries=binaries,pinned_files=pinned,
        optimizer='fresh for both arms; live optimizer is untouched',recurrent_state='new games at start, carried thereafter across 64-step rollouts',
        selection='Pilot only; no automatic deployment or promotions. Primary pure-Stockfish wins; secondary fixed mixed wins; check neural regressions.',
        live_worker_pid=worker['pid'])
    atomic(folder/'protocol.json',protocol);return protocol


def verify(protocol):
    for path,expected in protocol['pinned_files'].items():
        if digest(path)!=expected:raise ValueError('Pinned input changed: '+path)


def run(folder,protocol,state_folder):
    if not os.environ.get('SLURM_JOB_ID'):raise ValueError('Use existing allocated GPU')
    available=os.sched_getaffinity(0)
    occupied=set()
    # Narrow srun steps use the paused baseline's two cores. Explicitly reject
    # overlap with either active learner before launching any GPU work.
    live=Path(state_folder)
    for method in ('reconstruction','branching'):
        w=json.loads((live/'workers'/method/'worker.json').read_text())
        occupied.update(os.sched_getaffinity(w['pid']))
    if available&occupied:raise ValueError('Experiment CPU placement overlaps an active learner')
    verify(protocol)
    results=dict(status='running',used_seconds=0,started_at=time.time(),cpu_affinity=sorted(available),evaluations={},trials={})
    atomic(folder/'results.json',results);start=time.monotonic()
    env=dict({k:v for k,v in os.environ.items() if not k.startswith('DARKCHESS_')},OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',
        DARKCHESS_ENGINE=protocol['binaries']['engine'],DARKCHESS_ENGINE_NODES=str(protocol['engine']['nodes']),
        DARKCHESS_ENGINE_DEPTH=str(protocol['engine']['depth']),DARKCHESS_ENGINE_SKILL=str(protocol['engine']['skill']))
    env.pop('DARKCHESS_ENGINE_CURRICULUM_FILE',None)
    def execute(command,tag,environment):
        remaining=600-(time.monotonic()-start)
        if remaining<=0:raise TimeoutError('Ten-minute experiment cap reached')
        atomic(folder/'status.json',dict(stage=tag,at=time.time(),remaining_seconds=remaining,pid=os.getpid()))
        process=None
        try:
            with (folder/(tag+'.out')).open('w') as output:
                process=subprocess.Popen(command,cwd=folder/'runtime',env=environment,stdout=output,stderr=subprocess.STDOUT,start_new_session=True)
                code=process.wait(timeout=remaining)
            if code:raise RuntimeError(f'{tag} exited {code}; see its output')
        finally:
            if process is not None and process.poll() is None:
                os.killpg(process.pid,signal.SIGKILL);process.wait()
            results['used_seconds']=time.monotonic()-start;atomic(folder/'results.json',results)
    def evaluate(weights,tag):
        evaluation={}
        for mode,probability in [('mixed',.4),('pure',1.)]:
            rows=[]
            for i,seed in enumerate(protocol['evaluation_seeds']):
                label=f'{tag}-{mode}-{i}';command=[protocol['binaries']['engine_evaluator'],weights,str(protocol['engine_games_per_seed']),str(seed),'3']
                if mode=='mixed':command.append(protocol['foundation_weights'])
                execute(command,label,{**env,'DARKCHESS_ENGINE_CACHE':'0','DARKCHESS_ENGINE_MOVE_PROBABILITY':str(probability),'DARKCHESS_ENGINE_OPENING_MOVES':'0'})
                row=json.loads((folder/(label+'.out')).read_text().splitlines()[-1]);validate_outcomes(row,protocol['engine_games_per_seed']);rows.append(row)
            evaluation[mode]={k:sum(row[k] for row in rows) for k in ('wins','draws','losses','games')}
            evaluation[mode]['win_rate']=evaluation[mode]['wins']/evaluation[mode]['games'];evaluation[mode]['seeds']=rows
        label=tag+'-neural';report=folder/(label+'.json')
        command=[protocol['binaries']['neural_evaluator'],weights,'512','4',str(folder/'evaluation_pool.ini'),str(protocol['neural_games_per_opponent']),str(protocol['evaluation_seeds'][0]),'2',str(report)]
        execute(command,label,env);raw=json.loads(report.read_text())
        assert raw['league_id']==protocol['pool_id'] and len(raw['opponents'])==8
        for row in raw['opponents']:validate_outcomes(row,protocol['neural_games_per_opponent'])
        evaluation['neural']=dict(mean_win_rate=statistics.mean(row['wins']/protocol['neural_games_per_opponent'] for row in raw['opponents']),opponents=raw['opponents'])
        results['evaluations'][tag]=evaluation;atomic(folder/'results.json',results)
        print(json.dumps(dict(stage='evaluation_complete',name=tag,mixed=evaluation['mixed']['win_rate'],pure=evaluation['pure']['win_rate'],neural=evaluation['neural']['mean_win_rate'],used_seconds=results['used_seconds'])),flush=True)
    def interrupted(signum,frame):raise InterruptedError('Experiment interrupted')
    old_signal=signal.signal(signal.SIGTERM,interrupted)
    try:
        evaluate(protocol['start_weights'],'start')
        for arm in protocol['arms']:
            verify(protocol);tag=arm['id']
            command=json.loads((folder/(tag+'-command.json')).read_text())
            begun=time.monotonic();execute(command,tag+'-training',{**env,'DARKCHESS_ENGINE_CACHE':'1'})
            metrics_path=folder/'metrics'/(tag+'.jsonl');rows=[json.loads(line)['metrics'] for line in metrics_path.read_text().splitlines()]
            assert rows[-1]['agent_steps']==protocol['steps_per_arm'],'Incomplete training budget'
            weights=folder/'checkpoints/darkchess'/tag/f"{protocol['steps_per_arm']:016d}.bin"
            assert weights.exists() and Path(str(weights)+'.recon').exists()
            tail=rows[-min(16,len(rows)):]
            metrics={key:statistics.mean(row[key] for row in tail) for key in ('loss/entropy','loss/kl','loss/clipfrac','aux/board_reconstruction_loss','env/mixed_engine_win_rate','SPS')}
            results['trials'][tag]=dict(weights=str(weights),sha256=digest(weights),head_sha256=digest(str(weights)+'.recon'),agent_steps=rows[-1]['agent_steps'],training_seconds=time.monotonic()-begun,metrics=metrics,entropy_coefficient=arm['entropy_coefficient'])
            atomic(folder/'results.json',results);evaluate(str(weights),tag)
        verify(protocol);results['status']='complete';results['comparison']={mode:100*(results['evaluations']['exploration'][mode]['win_rate']-results['evaluations']['control'][mode]['win_rate']) for mode in ('mixed','pure')}
    except BaseException as error:
        results.update(status='incomplete',error=type(error).__name__);raise
    finally:
        signal.signal(signal.SIGTERM,old_signal);results['used_seconds']=time.monotonic()-start;atomic(folder/'results.json',results)
        atomic(folder/'status.json',dict(stage=results['status'],at=time.time(),used_seconds=results['used_seconds']))
    print(json.dumps(dict(status=results['status'],used_seconds=results['used_seconds'],comparison_pp=results['comparison'],report=str(folder/'results.json'))),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--state',type=Path,required=True);parser.add_argument('--folder',type=Path,required=True);parser.add_argument('--steps',type=int,default=6291456)
    args=parser.parse_args();args.state=args.state.resolve();args.folder=args.folder.resolve()
    protocol=prepare(args.state,args.folder,args.steps)
    run(args.folder,protocol,args.state)
