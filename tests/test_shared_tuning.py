import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
import tune_darkchess_shared as tuning


class SharedTuningTests(unittest.TestCase):
    def test_grid_stays_distinct_after_current_rate_changes(self):
        for current in (.0001,.0003,.0006):
            rows=tuning.candidates('baseline',current)
            values=[changes.get('train.learning_rate',current) for _,changes in rows]
            self.assertEqual(len(values),3)
            self.assertEqual(set(values),{.0001,.0003,.0006})

    def fixture(self, folder):
        live = folder/'live'
        live.mkdir()
        executable = live/'trainer'
        executable.write_bytes(b'unused test executable')
        archive = []
        for index in range(12):
            method = tuning.shared.METHODS[index % 3]
            weights = live/f'b{index:04d}.bin'
            weights.write_bytes(f'frozen {index}'.encode())
            if method == 'reconstruction':
                Path(str(weights)+'.recon').write_bytes(b'trained auxiliary head')
            archive.append(dict(id=weights.stem, method=method, weights=str(weights),
                sha256=tuning.digest(weights), source=f'/old-run/{131072*100:016d}.bin'))
        state = dict(archive=archive, pool_seed=73, version=5, hidden=512, layers=4,
            trainer=str(executable), evaluator=str(executable), total_agents=2048)
        state['pool'] = [b['id'] for b in tuning.shared.select_pool(archive, 73)]
        tuning.atomic_json(live/'registry.json', state)
        for method in tuning.shared.METHODS:
            worker = dict(method=method, runs=1, seed=73, latest_weights='/live-checkpoint.bin',
                          reconstruction_lambda=.1 if method == 'reconstruction' else 0)
            if method == 'branching':
                worker.update(distinct_first_moves=True, branching_options=dict(
                    initial_probability=.2, middle_probability=.8*2/3, end_probability=.8/3,
                    capture_probability=1, max_captures_per_game=5, max_captures_per_stage=5,
                    capture_interval_min=2, capture_interval_max=4))
            tuning.atomic_json(live/'workers'/method/'worker.json', worker)
        return live

    def test_only_requested_factors_change_and_controls_are_paired(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            protocol = tuning.prepare(root/'sweep', self.fixture(root))
            self.assertEqual(len(protocol['trials']), 9)
            self.assertTrue(all(set(t['overrides']) <= {'train.learning_rate'} for t in protocol['trials']))
            self.assertTrue(all(t['candidate'] == 'current' for t in protocol['trials'][:3]))
            for trial in protocol['trials']:
                control = next(t for t in protocol['trials'] if t['method'] == trial['method']
                               and t['candidate'] == 'current' and t['seed'] == trial['seed'])
                expected = set(trial['overrides']) | {'base.run_id', 'base.metrics_jsonl'}
                left = tuning.options_for(root/'sweep', protocol, control)
                right = tuning.options_for(root/'sweep', protocol, trial)
                actual = {k for k in left if left[k] != right[k]}
                self.assertEqual(actual, expected if trial != control else set())
                self.assertEqual(right['env.random_opponent_percent'], 0)
                self.assertEqual(right['base.reset_every_horizon'], 0)
                self.assertEqual(right['train.total_timesteps'], 2097152)
                self.assertEqual(right['train.entropy_schedule'], 'constant')
                self.assertAlmostEqual(right['train.ent_coef'], .002)
                self.assertEqual(right['selfplay.checkpoint_callback'], str(tuning.SCRIPT))
                self.assertEqual(right['selfplay.checkpoint_callback_state'], str(root/'sweep'))
                if trial['method'] == 'branching':
                    self.assertEqual(right['branching.distinct_first_moves'], 1)
                    self.assertEqual(right['branching.capture_interval_min'], 2)
                    self.assertAlmostEqual(sum(right['branching.'+s+'_probability']
                                               for s in ('initial', 'middle', 'end')), 1)
                if trial['method'] == 'reconstruction':
                    self.assertEqual(right['auxiliary.board_reconstruction'], 1)
                    self.assertEqual(right['auxiliary.head_load'], 'auto')

    def test_preparation_does_not_touch_live_state_and_inputs_are_independent(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            live = self.fixture(root)
            original = {p: p.read_bytes() for p in live.rglob('*') if p.is_file()}
            protocol = tuning.prepare(root/'sweep', live)
            self.assertEqual(original, {p: p.read_bytes() for p in live.rglob('*') if p.is_file()})
            for path in original:
                path.write_bytes(b'future live changes')
            tuning.verify(protocol)
            start = Path(protocol['starts']['reconstruction']['weights'])
            self.assertEqual(Path(str(start)+'.recon').read_bytes(), b'trained auxiliary head')
            start.chmod(0o644)
            start.write_bytes(b'corrupt experiment copy')
            with self.assertRaisesRegex(ValueError, 'Pinned tuning input changed'):
                tuning.verify(protocol)

    def test_cannot_prepare_over_live_state_or_use_partial_rollout_budgets(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            live = self.fixture(root)
            with self.assertRaisesRegex(ValueError, 'separate'):
                tuning.prepare(live/'tuning', live)
            with self.assertRaisesRegex(ValueError, 'whole number'):
                tuning.prepare(root/'sweep', live, steps=1)

    def test_evaluation_rejects_unbalanced_colors_and_pairs_controls_by_method_seed(self):
        protocol = dict(pool_id='fixed', games_per_opponent=4, opponents=[dict(id='b0000')])
        report = dict(backend='cuda_fp32', league_id='fixed', games_per_opponent=4, opponents=[
            dict(name='b0000', wins=2, draws=1, losses=1, invalids=0, white=[2, 0, 0], black=[0, 1, 1])])
        self.assertEqual(tuning.summarize(report, protocol)['mean_win_rate'], .5)
        invalid = copy.deepcopy(report)
        invalid['opponents'][0].update(white=[1, 0, 0], black=[1, 1, 1])
        with self.assertRaisesRegex(ValueError, 'unbalanced'):
            tuning.summarize(invalid, protocol)
        def row(method, candidate, seed, rate):
            return dict(method=method, candidate=candidate, seed=seed, mean_win_rate=rate,
                        white_win_rate=rate, black_win_rate=rate, training_seconds=1)
        rows = [row('baseline', 'current', 73, .2), row('reconstruction', 'current', 73, .7),
                row('reconstruction', 'lambda_0.3', 73, .8), row('baseline', 'lr_1e4', 137, .5)]
        comparison = tuning.comparison(rows)
        self.assertAlmostEqual(comparison[2]['paired_delta_pp'], 10)
        self.assertIsNone(comparison[3]['paired_delta_pp'])

    def test_runner_finishes_equal_budgets_and_resume_does_not_retrain(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root/'sweep'
            protocol = tuning.prepare(folder, self.fixture(root))
            launched = []

            class Process:
                def __init__(self, cmd, **_kwargs):
                    launched.append(cmd)
                    if cmd[1] == 'train':
                        opts = dict(arg[2:].split('=', 1) for arg in cmd[2:])
                        run_id = opts['base.run_id']
                        weights = folder/'checkpoints/darkchess'/run_id/'0000000002097152.bin'
                        weights.parent.mkdir(parents=True)
                        weights.write_bytes(run_id.encode())
                        if opts['auxiliary.board_reconstruction'] == '1':
                            Path(str(weights)+'.recon').write_bytes(b'updated head')
                        log = folder/'training/darkchess'/(run_id+'.ini')
                        log.parent.mkdir(parents=True, exist_ok=True)
                        log.write_text('[metrics]\nagent_steps=2097152\n')
                    else:
                        tuning.atomic_json(Path(cmd[-1]), dict(backend='cuda_fp32',
                            league_id=protocol['pool_id'], games_per_opponent=128,
                            opponents=[dict(name=b['id'], wins=64, draws=0, losses=64,
                                invalids=0, white=[32, 0, 32], black=[32, 0, 32])
                                for b in protocol['opponents']]))

                def wait(self, timeout=None):
                    return 0

                def poll(self):
                    return 0

            with patch.dict(tuning.os.environ, SLURM_JOB_ID='test'), \
                 patch.object(tuning, 'spare_cpu_affinity', return_value=[6, 7]), \
                 patch.object(tuning.os, 'sched_setaffinity'), \
                 patch.object(tuning.subprocess, 'Popen', Process):
                tuning.run(folder)
                self.assertEqual(sum(cmd[1] == 'train' for cmd in launched), 9)
                self.assertEqual(len(launched), 21)  # 9 training + 9 eval + 3 starting eval.
                results = json.loads((folder/'results.json').read_text())
                self.assertEqual(len(results['trials']), 9)
                self.assertEqual({r['metrics']['agent_steps'] for r in results['trials']}, {2097152})
                self.assertTrue(all(r['paired_delta_pp'] == 0 for r in results['comparison']))
                self.assertGreater(results['used_seconds'], 0)
                self.assertLess(results['used_seconds'], 1200)
                tuning.run(folder)
                self.assertEqual(len(launched), 21)
                results['used_seconds'] = 1200
                results['starts'].pop('baseline')
                tuning.atomic_json(folder/'results.json', results)
                with self.assertRaisesRegex(TimeoutError, 'Cumulative'):
                    tuning.run(folder)
                self.assertEqual(len(launched), 21)


if __name__ == '__main__':
    unittest.main()
