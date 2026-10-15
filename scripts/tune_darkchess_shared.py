#!/usr/bin/env python3
"""Prepare an isolated, bounded screen of the three live learners. Preparation uses no GPU."""
import argparse
import configparser
import hashlib
import json
import math
import os
from pathlib import Path
import random
import signal
import subprocess
import time

import darkchess_checkpoint_league as league
import darkchess_shared_league as shared
from evaluate_darkchess_paragons import atomic_json, digest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = Path(__file__).resolve()


def candidates(method):
    rows = [('current', {}), ('lr_1e4', {'train.learning_rate': .0001}),
            ('lr_6e4', {'train.learning_rate': .0006})]
    if method == 'reconstruction':
        rows += [(f'lambda_{value:g}', {'train.reconstruction_lambda': value})
                 for value in (0, .03, .3)]
    if method == 'branching':
        for fresh in (.1, .4):
            rows.append((f'fresh_{fresh:g}', {'branching.initial_probability': fresh,
                'branching.middle_probability': (1-fresh)*2/3,
                'branching.end_probability': (1-fresh)/3}))
    return rows


def prepare(folder, state_folder, steps=2097152, games=128, minutes=20, seeds=(73,)):
    folder, state_folder = folder.resolve(), state_folder.resolve()
    if folder.is_relative_to(state_folder) or state_folder.is_relative_to(folder):
        raise ValueError('Tuning output must be separate from the live league')
    if (folder/'protocol.json').exists():
        raise ValueError('Protocol already exists; use its run command to resume')
    state = shared.load(state_folder)
    rollout = state['total_agents']*64
    if not isinstance(steps, int) or steps <= 0 or steps % rollout:
        raise ValueError('Steps must be a positive whole number of current rollouts')
    if games < 2 or games % 2 or not math.isfinite(minutes) or minutes < 1:
        raise ValueError('Need even evaluation games and a finite positive time cap')
    if not seeds or len(set(seeds)) != len(seeds) or any(not 0 <= s < 2**31-808 for s in seeds):
        raise ValueError('Need distinct valid training seeds')
    workers = {m: json.loads((state_folder/'workers'/m/'worker.json').read_text())
               for m in shared.METHODS}
    if workers['reconstruction']['reconstruction_lambda'] != .1:
        raise ValueError('This screen expects the current reconstruction control lambda=0.1')
    if workers['branching'].get('branching_options', {}).get('initial_probability') != .2:
        raise ValueError('This screen expects the current branching control fresh=0.2')
    inputs = folder/'inputs'
    inputs.mkdir(parents=True, exist_ok=True)
    pinned = {}

    def snapshot(source, target, executable=False):
        shared.snapshot_file(source, target)
        if executable:
            target.chmod(0o555)
        pinned[str(target)] = digest(target)
        head = Path(str(target)+'.recon')
        if head.exists():
            pinned[str(head)] = digest(head)
        return str(target)

    # Archive files are immutable and never pruned. No lock or pause of a live learner.
    by_id = {b['id']: b for b in state['archive']}
    opponents = []
    for ident in state['pool']:
        bot = by_id[ident]
        if digest(bot['weights']) != bot['sha256']:
            raise ValueError('Frozen opponent changed: '+ident)
        target = inputs/'opponents'/(ident+'.bin')
        weights = snapshot(bot['weights'], target)
        if digest(target) != bot['sha256']:
            raise ValueError('Opponent copy differs from frozen archive')
        opponents.append(dict(id=ident, method=bot.get('method', 'baseline'),
                              weights=weights, sha256=bot['sha256']))
    if len(opponents) != 8:
        raise ValueError('Expected the current eight-bot neural pool')
    league.publish_pool(folder, dict(archive=opponents, pool=state['pool']))
    pool_id = hashlib.sha256(json.dumps([(b['id'], b['sha256']) for b in opponents]).encode()).hexdigest()
    config = configparser.ConfigParser(interpolation=None)
    config['league'] = dict(id=pool_id, coefficient='0.001', max_plies='10000')
    for bot in opponents:
        config['opponent.'+bot['id']] = dict(weights=bot['weights'], hidden_size=str(state['hidden']),
                                            num_layers=str(state['layers']))
    with (folder/'evaluation_pool.ini').open('w') as stream:
        config.write(stream)
    for path in (folder/'training_pool.ini', folder/'evaluation_pool.ini'):
        path.chmod(0o444)
        pinned[str(path)] = digest(path)
    starts, training, trainers = {}, {}, {}
    for method, worker in workers.items():
        bot = next(b for b in reversed(state['archive']) if b.get('method', 'baseline') == method)
        if digest(bot['weights']) != bot['sha256']:
            raise ValueError('Starting checkpoint changed: '+method)
        weights = snapshot(bot['weights'], inputs/'starts'/(method+'.bin'))
        if digest(weights) != bot['sha256']:
            raise ValueError('Starting checkpoint copy differs')
        if method == 'reconstruction' and not Path(weights+'.recon').exists():
            raise ValueError('Reconstruction start must include its trained prediction head')
        # Native checkpoints restore weights but not the schedule epoch. Keep
        # exploration at the frozen checkpoint's level during this short screen
        # instead of restarting beta at 0.02, often >100x its current value.
        local_steps = int(Path(bot['source']).stem)
        if local_steps <= 0 or local_steps % rollout:
            raise ValueError('Cannot infer the frozen checkpoint entropy phase')
        epoch = local_steps//rollout-1
        entropy = .02/(1+epoch)**.5
        starts[method] = dict(id=bot['id'], weights=weights, sha256=bot['sha256'],
                             entropy_epoch=epoch, entropy_coefficient=entropy)
        trainers[method] = snapshot(worker.get('trainer', state['trainer']),
                                    inputs/'executables'/('train_'+method), True)
        options = shared.training_options(folder, dict(worker, latest_weights=weights), state, steps)
        options.update({'base.checkpoint_interval': 0,
            'train.entropy_schedule': 'constant', 'train.ent_coef': entropy, 'train.anneal_ent_coef': 0,
            'selfplay.checkpoint_callback': str(SCRIPT),
            'selfplay.checkpoint_callback_state': str(folder),
            'selfplay.seed': 73})
        training[method] = {k: str(v) if isinstance(v, Path) else v for k, v in options.items()}
    evaluator = snapshot(state['evaluator'], inputs/'executables'/'evaluate', True)
    for path in (ROOT/'config/default.ini', ROOT/'config/darkchess.ini', SCRIPT,
                 ROOT/'scripts/darkchess_shared_league.py', ROOT/'scripts/darkchess_checkpoint_league.py',
                 ROOT/'scripts/evaluate_darkchess_paragons.py'):
        pinned[str(path)] = digest(path)
    trials = [dict(id=f'{method}_{name}_s{seed}', method=method, candidate=name, seed=seed, overrides=changes)
              for seed in seeds for method in shared.METHODS for name, changes in candidates(method)]
    random.Random(20261015).shuffle(trials)
    trials.sort(key=lambda t: t['candidate'] != 'current')
    protocol = dict(format=1, created_at=league.now(), source_state=str(state_folder),
        source_pool_version=state['version'], pool_id=pool_id, opponents=opponents, starts=starts,
        training=training, trainers=trainers, evaluator=evaluator, trials=trials, seeds=list(seeds),
        agent_steps_per_trial=steps, games_per_opponent=games, evaluation_seed=20261015,
        maximum_wall_seconds=minutes*60, pinned_files=pinned,
        selection_metric='mean_win_rate',
        notes=['One parameter at a time; current setting is the control for each method.',
               'Same policy, auxiliary head, fresh optimizer and RNG seed within each method/seed.',
               'Entropy held constant at each frozen checkpoint schedule phase; avoid high-entropy restart.',
               'Each method starts from its own latest frozen bot: this tunes continuation, not causal method superiority.',
               'Fixed neural opponents, equal agent steps, balanced-color evaluation; no promotions or live writes.',
               'Single-seed short screening only; confirm winners against controls with longer budgets and fresh seeds.',
               'Requested snapshot proportions may differ from realized proportions while the cache warms up.'])
    atomic_json(folder/'protocol.json', protocol)
    for trial in trials:
        atomic_json(folder/'commands'/(trial['id']+'.json'), command(folder, protocol, trial))
    atomic_json(folder/'status.json', dict(state='prepared_not_started', trials=len(trials),
                                         total_agent_steps=steps*len(trials)))
    return protocol


def options_for(folder, protocol, trial):
    options = dict(protocol['training'][trial['method']])
    options.update(trial['overrides'])
    options.update({'base.run_id': trial['id'], 'base.seed': trial['seed'],
        'env.seed': trial['seed'], 'selfplay.seed': trial['seed'],
        'base.metrics_jsonl': str(folder/'metrics'/(trial['id']+'.jsonl'))})
    return options


def command(folder, protocol, trial):
    return [protocol['trainers'][trial['method']], 'train'] + [
        f'--{k}={v}' for k, v in options_for(folder, protocol, trial).items()]


def verify(protocol):
    for path, sha in protocol['pinned_files'].items():
        if digest(path) != sha:
            raise ValueError('Pinned tuning input changed: '+path)


def summarize(report, protocol):
    if (report.get('backend') != 'cuda_fp32' or report['league_id'] != protocol['pool_id']
            or report['games_per_opponent'] != protocol['games_per_opponent']
            or [r['name'] for r in report['opponents']] != [b['id'] for b in protocol['opponents']]):
        raise ValueError('Evaluation does not match the fixed protocol')
    league.passes(report)  # Check outcomes and color balance, without requiring promotion.
    rows, games = report['opponents'], report['games_per_opponent']
    return dict(mean_win_rate=sum(r['wins']/games for r in rows)/len(rows),
        worst_win_rate=min(r['wins']/games for r in rows),
        mean_score=sum((r['wins']+.5*r['draws'])/games for r in rows)/len(rows),
        white_win_rate=sum(r['white'][0] for r in rows)/(games*len(rows)/2),
        black_win_rate=sum(r['black'][0] for r in rows)/(games*len(rows)/2))


def spare_cpu_affinity():
    available = os.sched_getaffinity(0)
    occupied = set().union(*map(set, shared.worker_cpu_affinities(available, 2).values()))
    spare = sorted(available-occupied)
    cores = {}
    for cpu in spare:
        topology = Path(f'/sys/devices/system/cpu/cpu{cpu}/topology')
        key = tuple(int((topology/name).read_text()) for name in ('physical_package_id', 'core_id'))
        cores.setdefault(key, []).append(cpu)
    if len(cores) < 2:
        raise ValueError('Run inside the full 8-CPU allocation; two spare physical cores are required')
    return sorted(cpu for group in list(cores.values())[:2] for cpu in group)


def run(folder):
    if not os.environ.get('SLURM_JOB_ID'):
        raise ValueError('Run tuning inside a GPU Slurm allocation, not on the login node')
    protocol = json.loads((folder/'protocol.json').read_text())
    verify(protocol)
    cpus = spare_cpu_affinity()
    os.sched_setaffinity(0, cpus)
    environment = dict(os.environ, OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    environment['PATH'] = str(shared.PYTHON.parent)+os.pathsep+environment['PATH']
    path = folder/'results.json'
    results = json.loads(path.read_text()) if path.exists() else dict(trials=[], starts={}, used_seconds=0)
    results['cpu_affinity'] = cpus

    def save():
        atomic_json(path, results)

    def execute(cmd, log):
        used = results['used_seconds']
        remaining = protocol['maximum_wall_seconds']-used
        if remaining <= 0:
            raise TimeoutError('Cumulative tuning time cap reached')
        # Reserve remaining budget before launch, so a killed runner cannot reset its cap.
        results['used_seconds'] = protocol['maximum_wall_seconds']
        save()
        begun, process = time.monotonic(), None
        try:
            with log.open('w') as stream:
                process = subprocess.Popen(cmd, cwd=ROOT, env=environment, start_new_session=True,
                    stdout=stream, stderr=subprocess.STDOUT)
                code = process.wait(timeout=remaining)
                if code:
                    raise RuntimeError(f'Command failed ({code}); see {log}')
        finally:
            if process is not None and process.poll() is None:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            results['used_seconds'] = used+time.monotonic()-begun
            save()

    def evaluate(weights, tag):
        report = folder/(tag+'.json')
        execute([protocol['evaluator'], str(weights), str(protocol['training']['baseline']['policy.hidden_size']),
            str(protocol['training']['baseline']['policy.num_layers']), str(folder/'evaluation_pool.ini'),
            str(protocol['games_per_opponent']), str(protocol['evaluation_seed']), '2', str(report)],
            folder/(tag+'.out'))
        return summarize(json.loads(report.read_text()), protocol)

    def status(state, **details):
        atomic_json(folder/'status.json', dict(state=state, at=league.now(), pid=os.getpid(),
            completed=len(results['trials']), total=len(protocol['trials']), **details))

    def interrupted(_signum, _frame):
        raise InterruptedError('Tuning interrupted')

    previous = signal.signal(signal.SIGTERM, interrupted)
    try:
        (folder/'metrics').mkdir(exist_ok=True)
        for method, start in protocol['starts'].items():
            if method not in results['starts']:
                status('evaluating_start', method=method)
                results['starts'][method] = evaluate(start['weights'], method+'_initial')
                save()
        for trial in protocol['trials']:
            if any(r['id'] == trial['id'] for r in results['trials']):
                continue
            verify(protocol)
            run_id = trial['id']
            weights = folder/'checkpoints/darkchess'/run_id/f"{protocol['agent_steps_per_trial']:016d}.bin"
            trained_path = folder/(run_id+'_trained.json')
            if trained_path.exists():
                trained = json.loads(trained_path.read_text())
                if digest(weights) != trained['sha256']:
                    raise ValueError('Completed trial checkpoint changed')
            else:
                status('training', trial=run_id)
                begun = time.monotonic()
                execute(command(folder, protocol, trial), folder/(run_id+'.out'))
                config = configparser.ConfigParser(interpolation=None)
                config.read(folder/'training/darkchess'/(run_id+'.ini'))
                metrics = {k: float(v) for k, v in config['metrics'].items()}
                if metrics['agent_steps'] != protocol['agent_steps_per_trial']:
                    raise ValueError('Trial did not finish the equal training budget')
                if trial['method'] == 'reconstruction' and not Path(str(weights)+'.recon').exists():
                    raise ValueError('Reconstruction checkpoint is missing its head')
                trained = dict(weights=str(weights), sha256=digest(weights), metrics=metrics,
                               training_seconds=time.monotonic()-begun)
                atomic_json(trained_path, trained)
            status('evaluating', trial=run_id)
            scores = evaluate(weights, run_id+'_evaluation')
            results['trials'].append(dict(trial, **trained, **scores))
            results['comparison'] = comparison(results['trials'])
            save()
        verify(protocol)
        status('screen_complete_needs_confirmation')
    except BaseException as error:
        status('stopped', error=str(error))
        raise
    finally:
        signal.signal(signal.SIGTERM, previous)


def comparison(rows):
    controls = {(r['method'], r['seed']): r for r in rows if r['candidate'] == 'current'}
    return [dict(method=r['method'], candidate=r['candidate'], seed=r['seed'],
        mean_win_rate=r['mean_win_rate'], white_win_rate=r['white_win_rate'], black_win_rate=r['black_win_rate'],
        paired_delta_pp=100*(r['mean_win_rate']-controls[(r['method'], r['seed'])]['mean_win_rate'])
            if (r['method'], r['seed']) in controls else None,
        training_seconds=r['training_seconds']) for r in rows]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    prep = sub.add_parser('prepare')
    prep.add_argument('--state', type=Path, default=ROOT/'logs/shared_league')
    prep.add_argument('--folder', type=Path, required=True)
    prep.add_argument('--steps', type=int, default=2097152)
    prep.add_argument('--games', type=int, default=128)
    prep.add_argument('--max-minutes', type=float, default=20)
    prep.add_argument('--seeds', type=int, nargs='+', default=[73])
    runner = sub.add_parser('run')
    runner.add_argument('--folder', type=Path, required=True)
    callback = sub.add_parser('checkpoint')
    callback.add_argument('--state')
    callback.add_argument('--weights')
    callback.add_argument('--step')
    args = parser.parse_args()
    if args.command == 'checkpoint':
        return  # Deliberately isolated: no promotion, registry or pool writes.
    folder = args.folder.resolve()
    with league.locked(folder, 'run.lock'):
        if args.command == 'prepare':
            protocol = prepare(folder, args.state, args.steps, args.games, args.max_minutes, args.seeds)
            print(json.dumps(dict(state='prepared_not_started', folder=str(folder),
                trials=len(protocol['trials']), total_agent_steps=args.steps*len(protocol['trials']))))
        else:
            run(folder)


if __name__ == '__main__':
    main()
