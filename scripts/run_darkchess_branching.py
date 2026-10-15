#!/usr/bin/env python3
"""Fixed-input, bounded live-branching comparison with complete-game evaluations."""
import argparse
import configparser
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time

from darkchess_tensorboard import ScalarWriter, consume

ROOT = Path(__file__).resolve().parents[1]
ROLLOUT = 8192 * 64


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2))
    temporary.replace(path)


def prepare(args):
    folder = args.folder.resolve()
    if (folder / 'protocol.json').exists():
        raise ValueError('Protocol already exists; run it or choose a new folder')
    if args.steps <= 0 or args.steps % ROLLOUT or args.eval_every % ROLLOUT or args.eval_every <= 0:
        raise ValueError('Step budgets must be positive multiples of 524288')
    if args.games < 2 or args.games % 2 or args.seconds < 60:
        raise ValueError('Need even evaluation game count and at least 60 seconds')
    if len(set(args.seeds)) != len(args.seeds) or any(s < 0 or s >= 2**31 - 808 for s in args.seeds):
        raise ValueError('Seeds must be distinct nonnegative integers below 2**31-808')
    old = json.loads(args.source_protocol.read_text())
    inputs = folder / 'inputs'
    inputs.mkdir(parents=True)
    opponents = []
    for bot in old['opponents']:
        bot = dict(bot)
        if bot['weights'] != 'uniform_random':
            if digest(bot['weights']) != bot['sha256']:
                raise ValueError('Opponent source changed: ' + bot['id'])
            target = inputs / (bot['id'] + '.bin')
            shutil.copyfile(bot['weights'], target)
            target.chmod(0o444)
            bot['weights'] = str(target)
        opponents.append(bot)
    initial = inputs / 'initial.bin'
    shutil.copyfile(args.weights, initial)
    initial.chmod(0o444)
    executables = inputs / 'executables'
    executables.mkdir()
    for name in ('puffer_darkchess', 'evaluate_darkchess_gpu'):
        shutil.copyfile(ROOT / 'build' / name, executables / name)
        (executables / name).chmod(0o555)
    opponents.insert(0, dict(id='initial_frozen', weights=str(initial), sha256=digest(initial)))
    training_pool = configparser.ConfigParser(interpolation=None)
    training_pool.read(args.source_protocol.parent / 'training_pool.ini')
    for section in training_pool.sections():
        training_pool[section]['weights'] = str(inputs / Path(training_pool[section]['weights']).name)
    with (folder / 'training_pool.ini').open('w') as stream:
        training_pool.write(stream)
    pool_id = hashlib.sha256(json.dumps(dict(opponents=opponents, visible_king_safety=1),
                                       sort_keys=True).encode()).hexdigest()
    manifests = []
    for offset in range(0, len(opponents), 8):
        config = configparser.ConfigParser(interpolation=None)
        config['league'] = dict(id=pool_id, coefficient='0.001', max_plies='10000', visible_king_safety='1')
        for bot in opponents[offset:offset+8]:
            config['opponent.' + bot['id']] = dict(weights=bot['weights'], hidden_size='512', num_layers='4')
        path = folder / f'evaluation_pool_{offset}.ini'
        with path.open('w') as stream:
            config.write(stream)
        manifests.append(str(path))
    options = dict(old['training'])
    options.update({
        'base.async': 0, 'base.reset_every_horizon': 0,
        'base.checkpoint_interval': args.eval_every // ROLLOUT,
        'base.load_model_path': str(initial),
        'auxiliary.board_reconstruction': 0, 'train.reconstruction_lambda': 0,
        'env.learner_black_percent': .5, 'env.visible_king_safety': 1,
        'train.total_timesteps': args.steps, 'selfplay.external_pool': str(folder / 'training_pool.ini'),
        'selfplay.checkpoint_callback': str(Path(__file__).resolve()),
        'branching.verify_clones': 0,
    })
    files = [executables / 'puffer_darkchess', executables / 'evaluate_darkchess_gpu',
             ROOT / 'config/default.ini', ROOT / 'config/darkchess.ini', Path(__file__).resolve(),
             folder / 'training_pool.ini', *map(Path, manifests)]
    protocol = dict(format=1, initial_weights=str(initial), initial_sha256=digest(initial),
                    initial_source=str(args.weights.resolve()), opponents=opponents, pool_id=pool_id,
                    evaluation_manifests=manifests, training=options, seeds=args.seeds,
                    trainer=str(executables / 'puffer_darkchess'),
                    evaluator=str(executables / 'evaluate_darkchess_gpu'),
                    games_per_opponent=args.games, evaluation_seed=20261224,
                    maximum_wall_seconds=args.seconds,
                    pinned_files={str(p): digest(p) for p in files},
                    note='Fresh optimizer: existing checkpoints contain weights only. Guarded profile '
                         'applies the same public-information filter to both players. No promotions. '
                         'Baseline keeps ordinary initial-position self-play; aux loss disabled.')
    save(folder / 'protocol.json', protocol)
    print(json.dumps(dict(prepared=str(folder), steps_per_trial=args.steps, seeds=args.seeds)), flush=True)


def verify(protocol):
    for path, expected in protocol['pinned_files'].items():
        if digest(path) != expected:
            raise ValueError('Pinned input changed: ' + path)
    for bot in protocol['opponents']:
        if bot['weights'] != 'uniform_random' and digest(bot['weights']) != bot['sha256']:
            raise ValueError('Frozen weights changed: ' + bot['id'])


def evaluate(state, weights, step):
    folder = Path(state['folder'])
    protocol = json.loads((folder / 'protocol.json').read_text())
    rows = []
    trial = folder / state['name']
    for offset, manifest in enumerate(protocol['evaluation_manifests']):
        output = trial / f'evaluation_{step}_{offset}.json'
        remaining = state['deadline'] - time.time()
        if remaining <= 0:
            raise TimeoutError('Comparison wall cap reached')
        subprocess.run([protocol.get('evaluator', str(ROOT / 'build/evaluate_darkchess_gpu')), str(weights), '512', '4', manifest,
                        str(protocol['games_per_opponent']), str(protocol['evaluation_seed'] + offset*101),
                        '8', str(output)], cwd=ROOT, check=True, timeout=remaining,
                       stdout=subprocess.DEVNULL)
        report = json.loads(output.read_text())
        if report['league_id'] != protocol['pool_id'] or report['backend'] != 'cuda_fp32':
            raise ValueError('Evaluation profile changed')
        for row in report['opponents']:
            games = protocol['games_per_opponent']
            if (row['invalids'] or sum(row['white']) != games//2 or sum(row['black']) != games//2
                    or row['wins']+row['draws']+row['losses'] != games):
                raise ValueError('Invalid evaluation or unequal color count')
        rows.extend(report['opponents'])
    neural = [row for row in rows if row['name'] != 'uniform_random']
    games = protocol['games_per_opponent']
    metrics = dict(agent_steps=step, **{
        'eval/mean_neural_score': sum(row['score'] for row in neural)/len(neural),
        'eval/mean_neural_win_rate': sum(row['wins']/games for row in neural)/len(neural),
        'eval/worst_neural_score': min(row['score'] for row in neural),
        'eval/white_win_rate': sum(row['white'][0] for row in neural)/(len(neural)*games/2),
        'eval/black_win_rate': sum(row['black'][0] for row in neural)/(len(neural)*games/2),
        'eval/wall_seconds_including_overhead': time.time()-state['started'],
    })
    with (trial / 'evaluations.jsonl').open('a') as stream:
        stream.write(json.dumps(dict(wall_time=time.time(), metrics=metrics, weights=str(weights)))+'\n')
    print(json.dumps(dict(event='evaluation', name=state['name'], metrics=metrics)), flush=True)


def plot(folder):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    for path in sorted(folder.glob('*/evaluations.jsonl')):
        records = [json.loads(line)['metrics'] for line in path.read_text().splitlines()]
        name = path.parent.name
        color = '#2675b8' if name.startswith('baseline') else '#d47d16'
        for axis, key, scale in zip(axes, ('agent_steps', 'eval/wall_seconds_including_overhead'), (1e6, 60)):
            axis.plot([r[key]/scale for r in records],
                      [100*r['eval/mean_neural_score'] for r in records], 'o-',
                      label=name, color=color, alpha=.8, linewidth=1.5)
            axis.grid(alpha=.2)
    axes[0].set_xlabel('Environment agent steps (millions)')
    axes[1].set_xlabel('Wall minutes, including setup, cloning and evaluation')
    axes[0].set_ylabel('Fixed neural pool score (%)')
    axes[1].legend(fontsize=8)
    fig.savefig(folder / 'strength.png', dpi=160)
    fig.savefig(folder / 'strength.svg')
    plt.close(fig)


def run(args):
    folder = args.folder.resolve()
    protocol = json.loads((folder / 'protocol.json').read_text())
    verify(protocol)
    deadline = time.time()+protocol['maximum_wall_seconds']
    order = [(method, seed) for index, seed in enumerate(protocol['seeds'])
             for method in (args.methods if index % 2 == 0 else list(reversed(args.methods)))]
    for method, seed in order:
        name = f'{method}_seed_{seed}'
        trial = folder / name
        if (trial / 'complete.json').exists():
            continue
        if trial.exists():
            raise ValueError('Interrupted trial exists; preserve it and prepare a new experiment: '+name)
        verify(protocol)
        trial.mkdir()
        state = dict(folder=str(folder), name=name, started=time.time(), deadline=deadline)
        save(trial / 'state.json', state)
        save(folder / 'status.json', dict(state='training', trial=name, pid=os.getpid(), deadline=deadline))
        evaluate(state, protocol['initial_weights'], 0)
        options = dict(protocol['training'])
        options.update({
            'base.run_id': name, 'base.seed': seed, 'env.seed': seed, 'selfplay.seed': seed,
            'base.log_dir': str(folder / 'training'), 'base.checkpoint_dir': str(folder / 'checkpoints'),
            'base.metrics_jsonl': str(trial / 'metrics.jsonl'),
            'selfplay.checkpoint_callback_state': str(trial / 'state.json'),
            'branching.enabled': int(method != 'baseline'),
            'branching.strategy': 'entropy' if method == 'entropy' else 'random',
        })
        command = [protocol.get('trainer', str(ROOT / 'build/puffer_darkchess')), 'train']+[f'--{k}={v}' for k,v in options.items()]
        save(trial / 'command.json', command)
        environment = dict(os.environ)
        environment['PATH'] = str(ROOT.parents[1] / '.venv/bin')+os.pathsep+environment['PATH']
        writer = ScalarWriter(folder / 'tensorboard' / name)
        offsets = [0, 0]
        paths = [trial / 'metrics.jsonl', trial / 'evaluations.jsonl']
        try:
            with (trial / 'trainer.out').open('w') as stream:
                process = subprocess.Popen(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT,
                                           env=environment, start_new_session=True)
                try:
                    while process.poll() is None:
                        for i,path in enumerate(paths):
                            offsets[i] = consume(path, writer, offsets[i])
                        if time.time() > deadline:
                            raise TimeoutError('Comparison wall cap reached')
                        time.sleep(.5)
                    if process.returncode:
                        raise subprocess.CalledProcessError(process.returncode, command)
                finally:
                    if process.poll() is None:
                        os.killpg(process.pid, signal.SIGTERM)
                        try: process.wait(timeout=10)
                        except subprocess.TimeoutExpired:
                            os.killpg(process.pid, signal.SIGKILL)
                            process.wait()
            for i,path in enumerate(paths):
                consume(path, writer, offsets[i])
        finally:
            writer.close()
        save(trial / 'complete.json', dict(elapsed_seconds=time.time()-state['started']))
        plot(folder)
    save(folder / 'status.json', dict(state='complete', trials=len(order)))
    plot(folder)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    prepare_parser = sub.add_parser('prepare')
    prepare_parser.add_argument('--folder', type=Path, required=True)
    prepare_parser.add_argument('--source-protocol', type=Path, required=True)
    prepare_parser.add_argument('--weights', type=Path, required=True)
    prepare_parser.add_argument('--steps', type=int, default=12582912)
    prepare_parser.add_argument('--eval-every', type=int, default=4194304)
    prepare_parser.add_argument('--games', type=int, default=512)
    prepare_parser.add_argument('--seeds', nargs='+', type=int, default=[73, 137])
    prepare_parser.add_argument('--seconds', type=int, default=900)
    run_parser = sub.add_parser('run')
    run_parser.add_argument('--folder', type=Path, required=True)
    run_parser.add_argument('--methods', nargs='+', choices=['baseline','random','entropy'], default=['baseline','random'])
    callback = sub.add_parser('checkpoint')
    callback.add_argument('--state', type=Path, required=True)
    callback.add_argument('--weights', type=Path, required=True)
    callback.add_argument('--step', type=int, required=True)
    plot_parser = sub.add_parser('plot')
    plot_parser.add_argument('--folder', type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'prepare': prepare(args)
    elif args.command == 'run':
        try: run(args)
        except Exception as error:
            save(args.folder.resolve() / 'status.json', dict(state='failed', error=str(error)))
            raise
    elif args.command == 'plot': plot(args.folder.resolve())
    else: evaluate(json.loads(args.state.read_text()), args.weights, args.step)


if __name__ == '__main__':
    main()
