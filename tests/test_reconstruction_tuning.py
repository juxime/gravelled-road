import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import tune_darkchess_reconstruction as tuning


class ReconstructionTuningTests(unittest.TestCase):
    def protocol(self, folder):
        archive = []
        for i in range(3):
            weights = folder / f"bot{i}.bin"
            weights.write_bytes(f"frozen {i}".encode())
            archive.append({"id": f"b{i:04d}", "weights": str(weights),
                            "sha256": tuning.digest(weights)})
        registry = folder / "registry.json"
        registry.write_text(json.dumps({"archive": archive, "pool": ["b0002", "b0001", "b0000"],
                                        "hidden": 512, "layers": 4}))
        return tuning.prepare(folder / "trial", registry, [0, 0.01, 0.1, 1], [73, 137],
                              25165824, 512, 2700)

    def test_matched_trials_only_change_lambda_and_run_name(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            protocol = self.protocol(folder)
            control = tuning.training_options(folder / "trial", protocol, 0, 73)
            for coefficient in (0.01, 0.1, 1):
                candidate = tuning.training_options(folder / "trial", protocol, coefficient, 73)
                differing = {k for k in control if control[k] != candidate[k]}
                self.assertEqual(differing, {"base.run_id", "train.reconstruction_lambda"})
            self.assertEqual(control["auxiliary.head_load"], "fresh")
            self.assertEqual(control["auxiliary.board_reconstruction"], 1)
            self.assertEqual(control["selfplay.checkpoint_callback"], "None")
            self.assertEqual(control["selfplay.opp_timeout_steps"], 0)
            self.assertEqual(protocol["learner_steps_per_trial"], 12582912)

    def test_snapshot_is_independent_and_mutation_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            protocol = self.protocol(folder)
            original = folder / "bot2.bin"
            original.write_bytes(b"unrelated future source change")
            tuning.verify(protocol)
            frozen = Path(protocol["initial_weights"])
            self.assertEqual(frozen.stat().st_mode & 0o222, 0)
            frozen.chmod(0o644)
            frozen.write_bytes(b"changed experiment input")
            with self.assertRaisesRegex(ValueError, "Fixed opponent changed"):
                tuning.verify(protocol)

    def test_comparison_pairs_by_seed_and_keeps_random_separate(self):
        def row(coefficient, seed, value):
            return {"lambda": coefficient, "seed": seed, "mean_neural_win_rate": value,
                    "min_neural_win_rate": value - 0.1, "random_win_rate": 1,
                    "metrics": {"aux/board_reconstruction_loss": 2}}
        rows = [row(0, 73, 0.6), row(0, 137, 0.8), row(0.1, 73, 0.7), row(0.1, 137, 0.8)]
        summary = tuning.comparison(rows, [0, 0.1], [73, 137])
        self.assertAlmostEqual(summary[1]["paired_delta_pp"], 5)
        self.assertEqual(summary[1]["paired_seeds"], 2)
        self.assertAlmostEqual(summary[1]["mean_neural_win_rate"], 0.75)
        self.assertEqual(summary[1]["random_win_rate"], 1)


if __name__ == "__main__":
    unittest.main()
