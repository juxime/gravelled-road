"""Integration checks; run with PUFFER_CUDA_TESTS=1 in a GPU allocation."""
import configparser
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(os.environ.get("PUFFER_CUDA_TESTS") == "1", "requires allocated CUDA device")
class CheckpointLeagueCudaTests(unittest.TestCase):
    def test_pool_reload_preserves_optimizer_and_frozen_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            initial = folder / "initial.bin"
            hidden = 64
            initial.write_bytes(bytes((hidden * (899 + 4674) + 3 * hidden * hidden) * 4))
            initial_hash = hashlib.sha256(initial.read_bytes()).hexdigest()
            pool = folder / "pool.ini"
            config = configparser.ConfigParser()
            for i in range(8):
                config[f"opponent.slot{i}"] = {"weights": str(initial)}
            with pool.open("w") as stream:
                config.write(stream)
            callback = folder / "callback.py"
            callback.write_text('''import argparse, configparser, hashlib, json, pathlib, shutil
p=argparse.ArgumentParser();p.add_argument("command");p.add_argument("--state");p.add_argument("--weights");p.add_argument("--step");a=p.parse_args()
folder=pathlib.Path(a.state);frozen=folder/"frozen.bin"
if not frozen.exists():
    shutil.copyfile(a.weights, frozen);frozen.chmod(0o444)
    (folder/"frozen.sha256").write_text(hashlib.sha256(frozen.read_bytes()).hexdigest())
    c=configparser.ConfigParser()
    for i in range(8): c["opponent.slot"+str(i)]={"weights":str(frozen)}
    with (folder/"pool.ini").open("w") as stream:c.write(stream)
''')
            options = {
                "base.run_id": "continuity", "base.load_model_path": initial,
                "base.log_dir": folder / "logs", "base.checkpoint_dir": folder / "checkpoints",
                "base.async": 0, "base.eval_episodes": 0, "base.checkpoint_interval": 1,
                "env.num_agents": 2, "env.num_bots": 0, "env.bot_policy": 1,
                "env.random_opponent_percent": 0.1,
                "vec.total_agents": 128, "vec.num_buffers": 2, "vec.num_threads": 2,
                "vec.num_policies": 9, "vec.hist_policy_percent": 1, "vec.league_layout": 1,
                "policy.hidden_size": hidden, "policy.num_layers": 1,
                "train.total_timesteps": 16384, "train.minibatch_size": 1024,
                "train.learning_rate": 0.001, "selfplay.enabled": 1, "selfplay.opp_timeout_steps": 0,
                "selfplay.eval_bot_games": 0, "selfplay.external_pool": pool,
                "selfplay.checkpoint_callback": callback, "selfplay.checkpoint_callback_state": folder}
            result = subprocess.run([str(ROOT / "build/puffer_darkchess"), "train"]
                                    + [f"--{k}={v}" for k, v in options.items()],
                                    cwd=ROOT, capture_output=True, text=True, timeout=90)
            self.assertEqual(result.returncode, 0, result.stdout[-2000:] + result.stderr)
            counters = re.findall(r"league_checkpoint step=(\d+) optimizer_updates=(\d+) frozen_unchanged=1", result.stdout)
            self.assertEqual(counters, [("8192", "4"), ("16384", "8")])
            frozen_hash = hashlib.sha256((folder / "frozen.bin").read_bytes()).hexdigest()
            self.assertEqual(frozen_hash, (folder / "frozen.sha256").read_text())
            self.assertNotEqual(frozen_hash, initial_hash)
            self.assertEqual(hashlib.sha256(initial.read_bytes()).hexdigest(), initial_hash)

    def test_random_opponent_cpu_and_gpu_match_with_balanced_colors(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            weights = folder / "zero.bin"
            weights.write_bytes(bytes((8 * (899 + 4674) + 3 * 8 * 8) * 4))
            manifest = folder / "random.ini"
            manifest.write_text("[league]\nid = " + "0" * 64
                                + "\ncoefficient = 0.001\nmax_plies = 60\n"
                                + "[opponent.uniform_random]\nweights = uniform_random\nhidden_size = 8\nnum_layers = 1\n")
            results = []
            for name in ("evaluate_darkchess_league", "evaluate_darkchess_gpu"):
                output = folder / (name + ".json")
                subprocess.run([str(ROOT / "build" / name), str(weights), "8", "1", str(manifest),
                                "64", "73", "2", str(output)], cwd=ROOT, check=True, timeout=30)
                results.append(json.loads(output.read_text())["opponents"])
            self.assertEqual(results[0], results[1])


if __name__ == "__main__":
    unittest.main()
