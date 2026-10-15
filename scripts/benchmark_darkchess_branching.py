"""Bounded sequential A/B throughput test; includes initialization and PPO work."""
import argparse
import json
import os
from pathlib import Path
import statistics
import subprocess
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol', type=Path, required=True)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--pool', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=4194304)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    args.output.mkdir(parents=True, exist_ok=True)
    common = json.loads(args.protocol.read_text())['training']
    common.update({
        'base.load_model_path': str(args.weights.resolve()),
        'base.checkpoint_interval': 0,
        'base.log_dir': str(args.output.resolve() / 'training'),
        'base.checkpoint_dir': str(args.output.resolve() / 'checkpoints'),
        'selfplay.external_pool': str(args.pool.resolve()),
        'auxiliary.board_reconstruction': 0, 'train.reconstruction_lambda': 0,
        'env.learner_black_percent': .5, 'env.visible_king_safety': 1,
        'train.learning_rate': 0, 'train.total_timesteps': args.steps,
        'base.async': 0, 'branching.verify_clones': 0,
    })
    reports = []
    # ABBA counterbalances warm caches and thermal drift. No concurrent trials.
    for index, method in enumerate(('baseline', 'random', 'random', 'baseline')):
        name = f'{index}_{method}'
        metrics = args.output.resolve() / f'{name}.jsonl'
        options = dict(common, **{
            'base.run_id': name, 'base.metrics_jsonl': str(metrics),
            'base.seed': 73, 'env.seed': 73, 'selfplay.seed': 73,
            'branching.enabled': int(method != 'baseline'),
        })
        command = [str(root / 'build/puffer_darkchess'), 'train']
        command += [f'--{k}={v}' for k, v in options.items()]
        (args.output / f'{name}.command.json').write_text(json.dumps(command, indent=2))
        start = time.monotonic()
        with (args.output / f'{name}.out').open('w') as output:
            subprocess.run(command, cwd=root, stdout=output, stderr=subprocess.STDOUT,
                           check=True, timeout=180)
        elapsed = time.monotonic() - start
        points = [json.loads(line) for line in metrics.read_text().splitlines()]
        last = points[-1]['metrics']
        report = dict(method=method, elapsed_seconds=elapsed, steps=args.steps,
                      steps_per_second=args.steps / elapsed, metrics=last)
        reports.append(report)
        (args.output / 'results.json').write_text(json.dumps(reports, indent=2))
        print(json.dumps(report), flush=True)
    medians = {method: statistics.mean(r['elapsed_seconds'] for r in reports
                                     if r['method'] == method)
               for method in ('baseline', 'random')}
    summary = dict(mean_seconds=medians,
                   wall_overhead_percent=100 * (medians['random'] / medians['baseline'] - 1),
                   note='Frozen weights (lr=0), full PPO work, guarded profile, wall includes setup/save.')
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
