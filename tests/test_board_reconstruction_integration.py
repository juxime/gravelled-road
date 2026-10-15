"""Actual BF16 trainer smoke checks, including CUDA graphs and async rollouts."""
import configparser
import math
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(os.environ.get("PUFFER_CUDA_TESTS") == "1", "requires allocated CUDA device")
class ReconstructionIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)

    def train(self, tag, enabled, coefficient, **overrides):
        options = {
            "base.run_id": tag, "base.log_dir": self.folder / "logs",
            "base.checkpoint_dir": self.folder / "checkpoints", "base.checkpoint_interval": 1,
            "base.eval_episodes": 0, "base.async": 0, "base.cudagraphs": 1,
            "auxiliary.board_reconstruction": int(enabled), "train.reconstruction_lambda": coefficient,
            "env.num_agents": 1, "env.num_bots": 1, "env.bot_policy": 1,
            "selfplay.enabled": 0, "selfplay.eval_bot_games": 0,
            "vec.total_agents": 128, "vec.num_buffers": 2, "vec.num_threads": 2,
            "policy.hidden_size": 64, "policy.num_layers": 1,
            "train.horizon": 16, "train.minibatch_size": 512, "train.total_timesteps": 6144,
            "train.learning_rate": 0.0003,
        }
        options.update(overrides)
        result = subprocess.run([str(ROOT / "build/puffer_darkchess"), "train"]
                                + [f"--{k}={v}" for k, v in options.items()],
                                cwd=ROOT, capture_output=True, text=True, timeout=90)
        self.assertEqual(result.returncode, 0, result.stderr + result.stdout[-3000:])
        config = configparser.ConfigParser(interpolation=None)
        config.read(self.folder / "logs/darkchess" / (tag + ".ini"))
        checkpoints = sorted((self.folder / "checkpoints/darkchess" / tag).glob("*.bin"))
        self.assertTrue(checkpoints)
        return checkpoints[-1], config, result.stdout

    def test_lambda_zero_matches_ppo_and_positive_lambda_updates_shared_policy(self):
        baseline, _, _ = self.train("ppo", False, 0)
        zero, metrics, _ = self.train("zero", True, 0)
        self.assertEqual(baseline.read_bytes(), zero.read_bytes())
        self.assertEqual(float(metrics["metrics"]["aux/weighted_loss"]), 0)
        positive, metrics, _ = self.train("positive", True, 0.1)
        self.assertNotEqual(positive.read_bytes(), zero.read_bytes())
        self.assertEqual(positive.stat().st_size, (64 * (899 + 4674) + 3 * 64 * 64) * 4)
        self.assertEqual(Path(str(positive) + ".recon").stat().st_size, 16 + 448 * 65 * 4)
        for key in ("aux/board_reconstruction_loss", "aux/hidden_piece_recall", "aux/occupancy_accuracy"):
            self.assertTrue(math.isfinite(float(metrics["metrics"][key])))
        self.assertGreater(float(metrics["metrics"]["aux/hidden_squares"]), 0)
        self.assertGreater(float(metrics["metrics"]["aux/hidden_enemy_pieces"]), 0)
        restored, _, _ = self.train("restored", True, 0.1, **{
            "base.load_model_path": positive, "auxiliary.head_load": "required", "train.learning_rate": 0})
        self.assertEqual(restored.read_bytes(), positive.read_bytes())
        self.assertEqual(Path(str(restored) + ".recon").read_bytes(), Path(str(positive) + ".recon").read_bytes())

    def test_async_graph_training_and_replay_export(self):
        weights, metrics, _ = self.train("async", True, 0.1, **{"base.async": 1})
        self.assertGreater(float(metrics["metrics"]["aux/hidden_squares"]), 0)
        html = self.folder / "replay.html"
        for color in ("white", "black"):
            subprocess.run([os.environ.get("PYTHON", "python3"), "scripts/record_darkchess_reconstruction.py",
                            str(weights), "--color", color, "--max-plies", "64", "--output", str(html)],
                           cwd=ROOT, check=True, capture_output=True, text=True, timeout=30)
            self.assertIn('id="predicted"', html.read_text())

    def test_frozen_pool_stays_compatible_and_unchanged(self):
        weights = self.folder / "frozen.bin"
        original = bytes((64 * (899 + 4674) + 3 * 64 * 64) * 4)
        weights.write_bytes(original)
        pool = self.folder / "pool.ini"
        pool.write_text("\n".join(f"[opponent.slot{i}]\nweights={weights}\n" for i in range(8)))
        _, metrics, stdout = self.train("league", True, 0.1, **{
            "base.load_model_path": weights, "env.num_agents": 2, "env.num_bots": 0,
            "vec.league_layout": 1, "vec.num_policies": 9, "vec.hist_policy_percent": 1,
            "selfplay.enabled": 1, "selfplay.external_pool": pool, "selfplay.opp_timeout_steps": 0})
        self.assertIn("frozen_unchanged=1", stdout)
        self.assertGreater(float(metrics["metrics"]["aux/hidden_enemy_pieces"]), 0)
        self.assertEqual(weights.read_bytes(), original)

    def test_live_branching_keeps_auxiliary_sequence_training(self):
        _, metrics, _ = self.train("branches", True, 0.1, **{
            "env.num_agents": 2, "env.num_bots": 0, "env.visible_king_safety": 1,
            "train.horizon": 64, "train.total_timesteps": 16384,
            "branching.enabled": 1, "branching.verify_clones": 1,
            "branching.capture_probability": 1, "branching.capacity_per_stage": 64,
            "branching.restore_capacity": 256,
            "branching.middle_min_ply": 2, "branching.middle_max_pieces": 32,
            "branching.end_min_ply": 6, "branching.end_max_pieces": 32,
            "branching.min_remaining_plies": 1})
        self.assertGreater(float(metrics["metrics"]["branch/consumed"]), 0)
        self.assertGreater(float(metrics["metrics"]["branch/verified_restores"]), 0)
        self.assertGreater(float(metrics["metrics"]["aux/hidden_squares"]), 0)
        self.assertTrue(math.isfinite(float(metrics["metrics"]["aux/board_reconstruction_loss"])))


if __name__ == "__main__":
    unittest.main()
