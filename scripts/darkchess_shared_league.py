#!/usr/bin/env python3
"""Three independent learners, one transactional frozen-opponent league."""
import argparse
import configparser
import copy
import json
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time

import darkchess_checkpoint_league as league
import darkchess_engine_curriculum as engine_curriculum
from evaluate_darkchess_paragons import atomic_json, digest

ROOT = Path(__file__).resolve().parents[1]
PYTHON = ROOT.parents[1] / '.venv/bin/python'
METHODS = ('baseline', 'reconstruction', 'branching')


def worker_cpu_affinities(available, cores_per_worker, topology=None, methods=METHODS):
    """Assign disjoint physical cores, retaining their allocated SMT siblings."""
    if isinstance(cores_per_worker,bool) or not isinstance(cores_per_worker,int) or cores_per_worker<1:
        raise ValueError('cpu_cores_per_worker must be a positive integer')
    if not methods or len(set(methods))!=len(methods) or any(m not in METHODS for m in methods):
        raise ValueError('cpu_worker_methods must contain distinct known workers')
    cores={}
    for cpu in sorted(available):
        if topology is None:
            folder=Path(f'/sys/devices/system/cpu/cpu{cpu}/topology')
            key=tuple(int((folder/name).read_text()) for name in ('physical_package_id','core_id'))
        else:key=topology[cpu]
        cores.setdefault(key,[]).append(cpu)
    required=len(methods)*cores_per_worker
    if len(cores)<required:
        raise ValueError(f'Need {required} physical CPU cores for the shared learners; '
                         f'only {len(cores)} available. Launch the shared group or worker '
                         'with enough CPUs for cpu_worker_methods.')
    groups=[cores[key] for key in sorted(cores)]
    return {method:sorted(cpu for group in groups[index*cores_per_worker:(index+1)*cores_per_worker]
                          for cpu in group) for index,method in enumerate(methods)}


def bind_worker_cpu(state, method):
    count=state.get('cpu_cores_per_worker')
    if count is None:return None
    plan=worker_cpu_affinities(os.sched_getaffinity(0),count,
                               methods=state.get('cpu_worker_methods',METHODS))
    if method not in plan:raise ValueError('Worker is excluded from cpu_worker_methods: '+method)
    os.sched_setaffinity(0,plan[method])
    actual=sorted(os.sched_getaffinity(0))
    if actual!=plan[method]:raise RuntimeError('Scheduler did not grant the assigned worker CPUs')
    return dict(cores_per_worker=count,affinity=actual,policy='disjoint_physical_cores')


def select_pool(archive, seed):
    """Four recent; four older including mandatory bots and method coverage."""
    eligible=[b for b in archive if not b.get('exclude_from_recent',False)]
    recent = list(reversed(eligible[-4:]))
    older = [b for b in archive if b not in recent]
    rng = random.Random(seed)
    chosen = [b for b in older if b.get('mandatory_pool_member',False)]
    if len(chosen)>4:raise ValueError('Mandatory older opponents exceed the four older pool slots')
    represented = {b.get('slot', b.get('method', 'baseline')) for b in recent+chosen}
    for method in METHODS:
        candidates = [b for b in older if b not in chosen and b.get('slot', b.get('method', 'baseline')) == method]
        if method not in represented and candidates and len(chosen)<4:
            chosen.append(rng.choice(candidates))
    rest = [b for b in older if b not in chosen]
    chosen += rng.sample(rest, min(4-len(chosen), len(rest)))
    return recent + chosen


def load(folder):
    state = json.loads((folder / 'registry.json').read_text())
    expected = [b['id'] for b in select_pool(state['archive'], state['pool_seed'])]
    if state['pool'] != expected or len(set(state['pool'])) != len(expected):
        raise ValueError('Shared pool does not match its archive and seed')
    return state


def refresh_sparring_foundation(state):
    """Both engine variants follow the newest immutable reconstruction bot."""
    engine=state.get('engine_opponent',{})
    method=engine.get('follow_frozen_method')
    if not method:return
    bot=next(b for b in reversed(state['archive']) if b.get('slot',b.get('method'))==method)
    engine['foundation']={k:bot[k] for k in ('id','weights','sha256')}
    engine['foundation']['method']=bot.get('method',method)
    engine['fallback']='latest frozen fog-of-war reconstruction '+bot['id']


def publish(folder, state):
    by_id = {b['id']: b for b in state['archive']}
    config = configparser.ConfigParser(interpolation=None)
    config['shared'] = {'version': str(state['version'])}
    for slot, bot in enumerate(league.training_slots([by_id[i] for i in state['pool']])):
        config[f'opponent.slot{slot}'] = {'weights': bot['weights'], 'bot_id': bot['id'],
                                          'method': bot.get('method', 'baseline')}
    engine=state.get('engine_opponent',{})
    if engine.get('cycle_enabled'):
        foundation=engine.get('foundation')
        if foundation:
            bot=dict(weights=foundation['weights'],id=foundation['id'])
        else:
            bot=next(b for b in reversed(state['archive']) if b.get('slot',b.get('method'))=='baseline')
        config['opponent.slot8']={'weights':bot['weights'],'bot_id':bot['id'],'method':'sparring_frozen'}
    path = folder / 'training_pool.ini'
    temporary = path.with_suffix('.tmp')
    with temporary.open('w') as stream:
        config.write(stream)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def snapshot_file(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    # A preemption or an old manager handing off to newer pool-selection code
    # can retry after immutable copies were written but before the state commit.
    if target.exists():
        if digest(source)!=digest(target):raise ValueError('Immutable snapshot already contains different weights')
    else:
        shutil.copyfile(source, target)
        target.chmod(0o444)
    head = Path(str(source)+'.recon')
    if head.exists():
        saved_head=Path(str(target)+'.recon')
        if saved_head.exists():
            if digest(head)!=digest(saved_head):raise ValueError('Immutable snapshot already contains a different reconstruction head')
        else:
            shutil.copyfile(head, saved_head)
            saved_head.chmod(0o444)
    return digest(target)


def prepare(args):
    folder = args.state.resolve()
    if (folder / 'registry.json').exists():
        raise ValueError('Shared state already exists')
    source = json.loads(args.source_registry.read_text())
    if not source['archive']:
        raise ValueError('Need the current nonempty frozen pool')
    selection = json.loads(args.selection.read_text())
    best = selection['best']
    if digest(best['weights']) != best['sha256']:
        raise ValueError('Selected initial checkpoint changed')
    archive = []
    for original in source['archive']:
        bot = copy.deepcopy(original)
        destination = folder / 'archive' / (bot['id']+'.bin')
        if snapshot_file(bot['weights'], destination) != bot['sha256']:
            raise ValueError('Imported frozen checkpoint changed')
        bot.update(weights=str(destination), method='baseline', imported=True)
        archive.append(bot)
    inputs = folder / 'inputs'
    initial = inputs / 'selected_initial.bin'
    snapshot_file(best['weights'], initial)
    baseline = inputs / 'baseline_resume.bin'
    snapshot_file(source['latest_weights'], baseline)
    executables = inputs / 'executables'
    executables.mkdir()
    for name in ('puffer_darkchess', 'evaluate_darkchess_gpu'):
        shutil.copyfile(ROOT / 'build' / name, executables / name)
        (executables / name).chmod(0o555)
    state = {'format': 1, 'seed': 73, 'hidden': 512, 'layers': 4, 'threshold': .9,
             'probe_games': 256, 'confirmation_games': 1024,
             'archive': archive, 'pool_seed': source['pool_seed'], 'pool': source['pool'],
             'version': 0, 'checks': 0, 'total_steps': 0, 'created_at': league.now(),
             'total_agents': 2048, 'minibatch_size': 8192, 'num_buffers': 1,
             'threads_per_worker': 2, 'checkpoint_interval': 48, 'cudagraphs': 0,
             'cpu_cores_per_worker': 2,
             'evaluation_every_checkpoints': args.evaluation_every_checkpoints,
             'deployment': 'three_workers_one_gpu',
             'selection': selection, 'source_registry': str(args.source_registry.resolve()),
             'original_baseline_steps': source['total_steps'],
             'reconstruction_lambda': args.reconstruction_lambda,
             'trainer': str(executables / 'puffer_darkchess'),
             'evaluator': str(executables / 'evaluate_darkchess_gpu'),
             'pinned_files': {str(p): digest(p) for p in [
                 executables/'puffer_darkchess', executables/'evaluate_darkchess_gpu',
                 ROOT/'config/default.ini', ROOT/'config/darkchess.ini',
                 ROOT/'scripts/darkchess_tensorboard.py', Path(__file__).resolve()]}}
    # Imported archives contain only baseline bots, preserving the current pool.
    if state['pool'] != [b['id'] for b in select_pool(archive, state['pool_seed'])]:
        # The original sampler used the identical random draw with no method quota.
        state['pool'] = [b['id'] for b in select_pool(archive, state['pool_seed'])]
    for method in METHODS:
        worker = folder / 'workers' / method
        worker.mkdir(parents=True)
        weights = baseline if method == 'baseline' else initial
        atomic_json(worker/'worker.json', {'method': method, 'shared_state': str(folder),
            'seed': 73, 'runs': 0, 'checks': 0, 'total_steps': 0, 'run_base_steps': 0,
            'latest_weights': str(weights), 'initial_weights': str(weights),
            'initial_sha256': digest(weights), 'status': 'ready', 'pool_version': 0,
            'reconstruction_lambda': args.reconstruction_lambda if method == 'reconstruction' else 0})
    atomic_json(folder/'registry.json', state)
    publish(folder, state)
    print(json.dumps({'prepared': str(folder), 'pool': state['pool'],
                      'new_network_initial': best, 'uniform_training_fraction': 0}), flush=True)


def verify(state):
    for path, sha in state['pinned_files'].items():
        if digest(path) != sha:
            raise ValueError('Pinned executable/configuration changed: '+path)


def training_options(folder, worker, state, steps):
    method = worker['method']
    algorithm = worker.get('algorithm', method)
    run_id = f"{worker.get('variant',method)}_{worker['runs']:06d}"
    worker_folder = folder/'workers'/method
    options = {
        'base.run_id': run_id, 'base.load_model_path': worker['latest_weights'],
        'base.log_dir': folder/'training', 'base.checkpoint_dir': folder/'checkpoints',
        'base.metrics_jsonl': worker_folder/'metrics'/(run_id+'.jsonl'),
        'base.seed': worker['seed'], 'base.async': 0, 'base.reset_every_horizon': 0,
        'base.cudagraphs': state.get('cudagraphs',1),
        'base.eval_episodes': 0, 'base.checkpoint_interval': state.get('checkpoint_interval',12),
        'env.num_agents': 2, 'env.num_bots': 0, 'env.bot_policy': 1,
        'env.random_opponent_percent': 0, 'env.learner_black_percent': .5,
        'env.visible_king_safety': 0, 'env.max_plies': 10000, 'env.seed': worker['seed'],
        'vec.total_agents': state.get('total_agents',8192), 'vec.num_buffers': state.get('num_buffers',2),
        'vec.num_threads': state.get('threads_per_worker',8),
        'vec.num_policies': 9, 'vec.hist_policy_percent': 1, 'vec.league_layout': 1,
        'policy.hidden_size': state['hidden'], 'policy.num_layers': state['layers'],
        'train.gpus': 1, 'train.total_timesteps': steps, 'train.horizon': 64,
        'train.minibatch_size': state.get('minibatch_size',32768),
        'train.learning_rate': worker.get('learning_rate',state.get('learning_rate',.0003)),
        'train.anneal_lr': 0, 'train.gamma': 1, 'train.gae_lambda': .95,
        'train.entropy_schedule': 'power_law', 'train.beta0': .02, 'train.beta_alpha': .5,
        'train.beta_epoch_offset': worker.get('entropy_schedule_epoch',0),
        'auxiliary.board_reconstruction': int(algorithm == 'reconstruction'),
        'auxiliary.head_load': 'auto', 'train.reconstruction_lambda': worker['reconstruction_lambda'],
        'branching.enabled': int(algorithm == 'branching'), 'branching.strategy': 'random',
        'branching.initial_probability': .4, 'branching.middle_probability': .4,
        'branching.end_probability': .2, 'branching.verify_clones': 0,
        'selfplay.enabled': 1, 'selfplay.external_pool': folder/'training_pool.ini',
        'selfplay.opp_timeout_steps': 0, 'selfplay.eval_bot_games': 0,
        'selfplay.eval_games': 0, 'selfplay.eval_league_games': 0, 'selfplay.eval_paragon_games': 0,
        'selfplay.checkpoint_callback': Path(__file__).resolve(),
        'selfplay.checkpoint_callback_state': worker_folder, 'teacher.enabled': 0,
    }
    if worker.get('entropy_coefficient') is not None:
        coefficient=worker['entropy_coefficient']
        if isinstance(coefficient,bool) or not isinstance(coefficient,(int,float)) or not math.isfinite(coefficient) or coefficient<0:
            raise ValueError('entropy_coefficient must be finite and nonnegative')
        options.update({'train.entropy_schedule':'constant','train.ent_coef':coefficient,
                        'train.anneal_ent_coef':0})
    if algorithm == 'branching' and worker.get('distinct_first_moves', False):
        options['branching.distinct_first_moves'] = 1
    if algorithm == 'branching':
        settings=worker.get('branching_options',{})
        for key in ('initial_probability','middle_probability','end_probability',
                    'capture_probability','max_captures_per_stage','max_captures_per_game',
                    'capacity_per_stage','restore_capacity','capture_interval_min','capture_interval_max'):
            if key in settings:options['branching.'+key]=settings[key]
    return options


def commit_promotion(folder, snapshot, worker, weights, probe, confirmation):
    """Compare-and-swap: never qualify a bot against an obsolete shared pool."""
    with league.locked(folder):
        current = load(folder)
        if current['version'] != snapshot['version'] or current['pool'] != snapshot['pool']:
            return 'pool_changed'
        candidate_sha = digest(weights)
        if any(b['sha256'] == candidate_sha for b in current['archive']):
            return 'already_frozen'
        # A preemption can leave the immutable copy just before the registry
        # commit. Preserve that unreferenced file without blocking the next ID.
        pending = folder/'archive'/f"b{len(current['archive']):04d}.bin"
        if pending.exists():
            orphan = folder/'orphans'/(pending.stem+'-'+digest(pending)+'.bin')
            orphan.parent.mkdir(exist_ok=True)
            pending.replace(orphan)
            head = Path(str(pending)+'.recon')
            if head.exists():head.replace(Path(str(orphan)+'.recon'))
        # Reuse the established immutable copy + independent qualification checks.
        league.freeze(folder, current, weights, probe, confirmation)
        bot = current['archive'][-1]
        bot.update(method=worker.get('variant',worker['method']), slot=worker['method'],
                   algorithm=worker.get('algorithm',worker['method']), worker_steps=worker['total_steps'],
                   learning_rate=worker.get('learning_rate',current.get('learning_rate',.0003)),
                   entropy_schedule_epoch=worker.get('entropy_schedule_epoch',0),
                   reconstruction_lambda=worker['reconstruction_lambda'],
                   distinct_first_moves=worker.get('distinct_first_moves', False),
                   branching_options=copy.deepcopy(worker.get('branching_options',{})),
                   qualified_pool_version=snapshot['version'])
        if worker.get('entropy_coefficient') is not None:
            bot.update(entropy_schedule='constant',entropy_coefficient=worker['entropy_coefficient'])
        current['pool'] = [b['id'] for b in select_pool(current['archive'], current['pool_seed'])]
        current['version'] += 1
        current['updated_at'] = league.now()
        refresh_sparring_foundation(current)
        atomic_json(folder/'registry.json', current)
        publish(folder, current)
        print(json.dumps({'event': 'shared_promoted', 'method': worker['method'],
                          'bot': bot['id'], 'version': current['version'], 'pool': current['pool']}), flush=True)
        return bot['id']


def prune_checkpoints(folder, worker, weights):
    """Retain two recovery checkpoints even when no evaluation is due."""
    snapshots = sorted((folder/'checkpoints/darkchess').glob(worker.get('variant',worker['method'])+'_*/*.bin'),
                       key=lambda p:p.stat().st_mtime_ns, reverse=True)
    for old in snapshots[2:]:
        if old.resolve() != weights.resolve():
            Path(str(old)+'.recon').unlink(missing_ok=True)
            old.unlink()


def checkpoint(args):
    worker_folder = args.state.resolve()
    worker_path = worker_folder/'worker.json'
    with league.locked(worker_folder, 'checkpoint.lock'):
        worker = json.loads(worker_path.read_text())
        if args.weights.parent.name != worker['run_id']:
            raise ValueError('Checkpoint belongs to a different worker run')
        folder = Path(worker['shared_state'])
        worker.update(latest_weights=str(args.weights.resolve()),
                      total_steps=worker['run_base_steps']+args.step, updated_at=league.now())
        worker['entropy_schedule_epoch'] = worker.get('run_entropy_epoch_offset',0) + args.step//worker.get('rollout_steps',2048*64)
        worker['checks'] += 1
        worker['checkpoints_since_evaluation'] = worker.get('checkpoints_since_evaluation',0)+1
        atomic_json(worker_path, worker)  # Recovery checkpoint survives a killed evaluation.
        if (folder/'STOP').exists() or (worker_folder/'STOP').exists():
            worker['status'] = 'stopped';atomic_json(worker_path, worker)
            return 3
        engine_restart=worker_folder/'RESTART_ENGINE'
        if worker.pop('restart_requested',None) or engine_restart.exists():
            engine_restart.unlink(missing_ok=True)
            worker['status'] = 'restarting';atomic_json(worker_path,worker)
            prune_checkpoints(folder,worker,args.weights)
            return 3
        with league.locked(folder):
            state = load(folder)
            state['checks'] += 1
            state['total_steps'] = sum(json.loads((folder/'workers'/m/'worker.json').read_text())['total_steps']
                                       for m in METHODS)
            state['updated_at'] = league.now()
            atomic_json(folder/'registry.json', state)
            publish(folder, state)  # Also repairs a publication interrupted by a crash.
            snapshot = copy.deepcopy(state)
        cadence = state.get('evaluation_every_checkpoints',1)
        if isinstance(cadence,bool) or not isinstance(cadence,int) or cadence<1:
            raise ValueError('evaluation_every_checkpoints must be a positive integer')
        if worker['checkpoints_since_evaluation'] < cadence:
            # Native training still reloads the published pool after this hook.
            # Keep the last real evaluation and its history unchanged.
            worker.update(status='training', pool_version=state['version'])
            atomic_json(worker_path,worker)
            prune_checkpoints(folder,worker,args.weights)
            print(json.dumps({'event':'shared_checkpoint','method':worker['method'],
                'steps':worker['total_steps'],'evaluation':'skipped',
                'checkpoints_since_evaluation':worker['checkpoints_since_evaluation'],
                'evaluation_every_checkpoints':cadence,'pool_version':state['version']}),flush=True)
            return 0
        engine_curriculum.check(folder,worker,snapshot,args.weights)
        if engine_restart.exists():
            engine_restart.unlink()
            worker['status']='restarting';atomic_json(worker_path,worker)
            prune_checkpoints(folder,worker,args.weights)
            return 3
        league.EVALUATOR = Path(state['evaluator'])
        opponents = [next(b for b in state['archive'] if b['id'] == ident) for ident in state['pool']]
        seed = (state['seed']+state['checks']*10007) % 2000000000
        tag = f"{worker['method']}-{worker['checks']:06d}-v{state['version']}"
        worker['status'] = 'evaluating';atomic_json(worker_path, worker)
        probe = league.evaluate(folder, snapshot, args.weights, opponents, state['probe_games'], seed, tag+'-probe')
        promotion = None
        if league.passes(probe, state['threshold']):
            confirmation = league.evaluate(folder, snapshot, args.weights, opponents,
                                           state['confirmation_games'], seed+1000003, tag+'-confirmation')
            if league.passes(confirmation, state['threshold']):
                promotion = commit_promotion(folder, snapshot, worker, args.weights, probe, confirmation)
        with league.locked(folder):
            latest = load(folder)
            publish(folder, latest)
        worker.update(status='training', pool_version=latest['version'],
                      checkpoints_since_evaluation=0,last_evaluation_checkpoint=worker['checks'],
                      last_evaluation={
            'at': league.now(), 'pool_version': snapshot['version'], 'pool': snapshot['pool'],
            'probe': str(folder/'evaluations'/(tag+'-probe')/'report.json'),
            'win_rates': {r['name']: r['wins']/probe['games_per_opponent'] for r in probe['opponents']},
            'promotion': promotion})
        atomic_json(worker_path, worker)
        metrics = {'agent_steps': worker['total_steps'], 'shared/pool_version': latest['version'],
                   'eval/pool_version': snapshot['version'],
                   'shared/frozen_bots': len(latest['archive']),
                   'eval/minimum_win_rate': min(worker['last_evaluation']['win_rates'].values()),
                   'eval/mean_win_rate': sum(worker['last_evaluation']['win_rates'].values())/len(opponents)}
        for row in probe['opponents']:
            metrics['eval/vs_'+row['name']] = row['wins']/probe['games_per_opponent']
        with Path(worker['evaluation_metrics']).open('a') as stream:
            stream.write(json.dumps({'wall_time': time.time(), 'metrics': metrics})+'\n')
        prune_checkpoints(folder,worker,args.weights)
        print(json.dumps({'event': 'shared_evaluation', 'method': worker['method'],
                          'steps': worker['total_steps'], **worker['last_evaluation']}), flush=True)
    return 0


def run(args):
    folder = args.state.resolve()
    worker_folder = folder/'workers'/args.worker
    with league.locked(worker_folder, 'run.lock'):
        placement=bind_worker_cpu(load(folder),args.worker)
        pending=json.loads((worker_folder/'worker.json').read_text()).get('pretraining')
        if pending and pending.get('status')!='complete':
            if complete_pretraining(folder,args.worker,pending) is False:
                return 0
        elif pending and (worker_folder/'STOP').exists():
            if (worker_folder/'STOP').read_text().strip()=='pretraining:'+pending['id']:
                (worker_folder/'STOP').unlink()
        state=load(folder)
        if 'ppo_enabled_workers' in state and args.worker not in state['ppo_enabled_workers']:
            (worker_folder/'STOP').write_text('PPO paused by user; offline pretraining remains separate.\n')
            return 0
        while not (folder/'STOP').exists() and not (worker_folder/'STOP').exists():
            with league.locked(folder):
                state = load(folder);verify(state);publish(folder, state)
            worker = json.loads((worker_folder/'worker.json').read_text())
            if not Path(worker['latest_weights']).is_file():
                raise ValueError('Missing resume weights')
            worker['runs'] += 1
            worker['run_base_steps'] = worker['total_steps']
            options = training_options(folder, worker, state, args.steps)
            worker['run_entropy_epoch_offset'] = options['train.beta_epoch_offset']
            worker['rollout_steps'] = options['vec.total_agents']*options['train.horizon']
            run_id = options['base.run_id']
            metrics = worker_folder/'metrics'
            metrics.mkdir(exist_ok=True)
            worker.update(status='starting', run_id=run_id, pool_version=state['version'],
                          evaluation_metrics=str(metrics/(run_id+'.eval.jsonl')),
                          job=os.environ.get('SLURM_JOB_ID'), host=os.uname().nodename)
            if placement is not None:worker['cpu_placement']=placement
            atomic_json(worker_folder/'worker.json', worker)
            command = [worker.get('trainer',state['trainer']), 'train']+[f'--{k}={v}' for k,v in options.items()]
            log = worker_folder/(run_id+'.out')
            atomic_json(worker_folder/'active.json', {'at':league.now(), 'command':command,
                        'log':str(log), 'metrics':str(options['base.metrics_jsonl']), 'job':worker['job'],
                        'cpu_placement':placement})
            environment = dict(os.environ)
            environment['PATH'] = str(PYTHON.parent)+os.pathsep+environment['PATH']
            environment['OMP_NUM_THREADS'] = str(state.get('threads_per_worker',8))
            environment['OPENBLAS_NUM_THREADS']='1'
            environment['MKL_NUM_THREADS']='1'
            bridges = []
            with log.open('a') as stream:
                process = subprocess.Popen(command, cwd=ROOT, env=environment, stdout=stream,
                                           stderr=subprocess.STDOUT)
                worker.update(status='training',pid=process.pid)
                atomic_json(worker_folder/'worker.json',worker)
                for path, offset in ((options['base.metrics_jsonl'], worker['run_base_steps']),
                                     (worker['evaluation_metrics'], 0)):
                    bridges.append(subprocess.Popen([str(PYTHON), str(ROOT/'scripts/darkchess_tensorboard.py'),
                        str(path), '--logdir', str(folder/'tensorboard'/args.worker), '--follow',
                        '--pid', str(process.pid), '--step-offset', str(offset)], cwd=ROOT, env=environment))
                print(json.dumps({'event':'training', 'method':args.worker, 'pid':process.pid,
                                  'log':str(log), 'job':worker['job']}), flush=True)
                code = process.wait()
            for bridge in bridges:
                bridge.wait(timeout=15)
            worker = json.loads((worker_folder/'worker.json').read_text())
            worker['status'] = 'failed' if code else 'stopped'
            atomic_json(worker_folder/'worker.json', worker)
            if code:
                raise RuntimeError('Trainer failed: '+str(log))
            if args.once:
                break
    return 0


def pretraining_handoff_passes(result, plan):
    required=plan.get('minimum_teacher_accuracy')
    if required is None:return result.get('status')=='complete'
    selection=result.get('selected_validation',{})
    teacher=selection.get('teacher',selection.get('lc0',{}))
    reference=result.get('expert_reference',{})
    expert=selection.get('expert',{})
    return (result.get('status')=='complete' and result.get('target_reached') is True
        and result.get('stop_reason')=='target_accuracy'
        and teacher.get('teacher_accuracy',-1)>=required
        and selection.get('fresh_pretraining_accuracy',-1)>=required
        and selection.get('fresh_pretraining_n',0)>=plan.get('minimum_fresh_labels',2048)
        and selection.get('expert_consistent') is True
        and expert.get('human_accuracy',-1)>=reference.get('human_accuracy',2)-plan.get('expert_accuracy_drop',.02)
        and expert.get('human_ce',float('inf'))<=reference.get('human_ce',-1)*(1+plan.get('expert_ce_increase',.10)))


def complete_pretraining(folder, slot, plan):
    """Resume the authorized offline phase, then replace only this saved slot."""
    directory=folder/'workers'/slot
    result_path=Path(plan['result'])
    if not result_path.exists():
        for path,sha in plan.get('pinned_files',{}).items():
            if digest(path)!=sha:raise ValueError('Pinned pretraining input changed: '+path)
        if plan.get('prepare_command') and not Path(plan['dataset_manifest']).exists():
            worker=json.loads((directory/'worker.json').read_text())
            worker['status']='preparing_pretraining_data';atomic_json(directory/'worker.json',worker)
            with (directory/'pretraining-data.out').open('a') as stream:
                subprocess.run(plan['prepare_command'],cwd=plan['cwd'],stdout=stream,stderr=subprocess.STDOUT,check=True)
        with (directory/'pretraining.out').open('a') as stream:
            process=subprocess.Popen(plan['command'],cwd=plan['cwd'],stdout=stream,stderr=subprocess.STDOUT)
            worker=json.loads((directory/'worker.json').read_text())
            worker.update(status='pretraining',pid=process.pid,pretraining_pid=process.pid,
                manager_pid=os.getpid(),host=os.uname().nodename,updated_at=league.now())
            atomic_json(directory/'worker.json',worker)
            code=process.wait()
            if code:
                worker=json.loads((directory/'worker.json').read_text())
                worker.update(status='pretraining_failed',pretraining_returncode=code,updated_at=league.now())
                atomic_json(directory/'worker.json',worker)
                raise subprocess.CalledProcessError(code,plan['command'])
    result=json.loads(result_path.read_text())
    if plan.get('minimum_teacher_accuracy') is not None and not pretraining_handoff_passes(result,plan):
        with league.locked(directory,'checkpoint.lock'):
            worker=json.loads((directory/'worker.json').read_text())
            worker['status']='pretraining_paused'
            worker['pretraining']={**plan,'status':'paused','hold_reason':result.get('stop_reason','accuracy_gate_not_met'),
                'result_sha256':digest(result_path),'paused_at':league.now()}
            atomic_json(directory/'worker.json',worker)
        print(json.dumps(dict(event='pretraining_handoff_held',slot=slot,
            required_accuracy=plan['minimum_teacher_accuracy'],reason=worker['pretraining']['hold_reason'])),flush=True)
        return False
    source=Path(result['weights'])
    if result.get('status')!='complete' or digest(source)!=result['sha256'] or not Path(str(source)+'.recon').is_file():
        raise ValueError('Invalid completed reconstruction pretraining artifact')
    with league.locked(directory,'checkpoint.lock'):
        old=json.loads((directory/'worker.json').read_text())
        if old.get('pretraining',{}).get('status')=='complete':return
        backup=folder/'inputs'/'pretraining-transitions'/plan['id']
        backup.mkdir(parents=True,exist_ok=True)
        atomic_json(backup/'previous-worker.json',old)
        snapshot_file(old['latest_weights'],backup/'paused-branching.bin')
        destination=backup/'pretrained-reconstruction.bin'
        if snapshot_file(source,destination)!=result['sha256']:
            raise ValueError('Pretraining copy changed')
        replacement=dict(method=slot,algorithm='reconstruction',variant='pretrained_reconstruction',
            display_name='Pretrained reconstruction',shared_state=str(folder),seed=old['seed'],runs=0,checks=0,
            total_steps=0,run_base_steps=0,latest_weights=str(destination),initial_weights=str(destination),
            initial_sha256=result['sha256'],status='ready',pool_version=old['pool_version'],
            reconstruction_lambda=.1,learning_rate=.0006,entropy_schedule_epoch=plan['entropy_epoch'],
            pretraining={**plan,'status':'complete','completed_at':league.now(),'result_sha256':digest(result_path)},
            replacement_backup=str(backup),trainer=old.get('trainer') or load(folder)['trainer'])
        if plan.get('preserve_worker_history'):
            # A fresh-data continuation changes weights, not the learner's PPO
            # identity, accumulated steps, run numbering or exploration clock.
            replacement={**old,**{key:replacement[key] for key in
                ('latest_weights','status','pretraining','replacement_backup')}}
            replacement['last_evaluation']=None
            replacement.pop('last_evaluation_checkpoint',None)
            replacement['checks_since_pretraining']=0
            replacement['checkpoints_since_evaluation']=0
        with league.locked(folder):
            state=load(folder)
            state.setdefault('learner_transitions',[]).append(dict(at=league.now(),slot=slot,
                variant=replacement['variant'],initial_sha256=result['sha256'],pretraining_id=plan['id']))
            atomic_json(directory/'worker.json',replacement)
            atomic_json(folder/'registry.json',state)
        pause=directory/'STOP'
        enabled=state.get('ppo_enabled_workers',METHODS)
        if slot not in enabled:
            pause.write_text('Completed pretraining held separately: reconstruction-only PPO.\n')
        elif pause.exists() and pause.read_text().strip()=='pretraining:'+plan['id']:
            pause.unlink()
        print(json.dumps(dict(event='pretraining_joined_league' if slot in enabled else 'pretraining_completed_held',slot=slot,variant=replacement['variant'],
                              pretraining_updates=result['updates'],reconstruction_lambda=.1)),flush=True)


def status(folder):
    state = load(folder)
    by_id = {b['id']:b for b in state['archive']}
    result = {'version':state['version'], 'archive_count':len(state['archive']),
              'evaluation_every_checkpoints':state.get('evaluation_every_checkpoints',1),
              'pool':[{'id':ident, 'method':by_id[ident].get('method','baseline')} for ident in state['pool']],
              'workers':{}}
    for method in METHODS:
        worker = json.loads((folder/'workers'/method/'worker.json').read_text())
        result['workers'][method] = {k:worker.get(k) for k in
            ('status','job','host','total_steps','runs','pool_version','reconstruction_lambda',
             'checkpoints_since_evaluation','last_evaluation_checkpoint','last_evaluation')}
    print(json.dumps(result,indent=2))


def run_group(args):
    """Pack the three workers into one allocated GPU; serialize group launches."""
    folder=args.state.resolve()
    with league.locked(folder,'group.lock'):
        processes=[]
        methods=[]
        failures={method:0 for method in METHODS}
        def launch(method):
            output=(folder/'workers'/method/'manager.out').open('a')
            process=subprocess.Popen([str(PYTHON),str(ROOT/'scripts/darkchess_worker_supervisor.py'),
                '--state',str(folder),'--worker',method,'--steps',str(args.steps),'--watch-existing',
                '--startup-seconds',str(load(folder).get('pretraining_startup_seconds',600))],
                cwd=ROOT,stdout=output,stderr=subprocess.STDOUT)
            output.close()
            return process
        try:
            for method in METHODS:
                processes.append(launch(method));methods.append(method)
            while any(p.poll() is None for p in processes):
                for index,process in enumerate(processes):
                    method=methods[index]
                    if process.poll() not in (None,0) and failures[method]<3:
                        failures[method]+=1
                        print(f'Restarting only {method} from its saved checkpoint (attempt {failures[method]})',flush=True)
                        processes[index]=launch(method)
                time.sleep(2)
        finally:
            for p in processes:
                if p.poll() is None:p.terminate()
            for p in processes:
                try:p.wait(timeout=10)
                except subprocess.TimeoutExpired:p.kill();p.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['prepare','run','run-group','checkpoint','status'])
    parser.add_argument('--state', type=Path, required=True)
    parser.add_argument('--worker', choices=METHODS)
    parser.add_argument('--source-registry', type=Path)
    parser.add_argument('--selection', type=Path)
    parser.add_argument('--reconstruction-lambda', type=float, default=1)
    parser.add_argument('--evaluation-every-checkpoints',type=int,default=4,
                        help='Promotion evaluation cadence when preparing a new shared league')
    parser.add_argument('--weights', type=Path)
    parser.add_argument('--step', type=int, default=0)
    parser.add_argument('--steps', type=int, default=1000000000000)
    parser.add_argument('--once', action='store_true')
    args = parser.parse_args()
    if (args.steps < 524288 or args.step < 0 or args.evaluation_every_checkpoints<1
            or not 0 < args.reconstruction_lambda < float('inf')):
        parser.error('Invalid steps or auxiliary coefficient')
    if args.command == 'prepare':
        if not args.source_registry or not args.selection:
            parser.error('prepare requires --source-registry and --selection')
        prepare(args)
    elif args.command == 'run-group':return run_group(args)
    elif args.command == 'run':
        if not args.worker:parser.error('run requires --worker')
        return run(args)
    elif args.command == 'checkpoint':
        if args.weights is None:parser.error('checkpoint requires --weights')
        return checkpoint(args)
    else:status(args.state.resolve())
    return 0


if __name__ == '__main__':
    sys.exit(main())
