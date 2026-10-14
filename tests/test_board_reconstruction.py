import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from record_darkchess_reconstruction import render


class BoardReconstructionTests(unittest.TestCase):
    def test_labels_never_enter_observations_and_match_every_frame(self):
        (ROOT / "build").mkdir(exist_ok=True)
        binary = ROOT / "build/test_darkchess_reconstruction"
        subprocess.run(["gcc", "-std=c11", "-O2", "-DPUFFER_HEADLESS", "-I.", "-Isrc",
                        "tests/test_darkchess_reconstruction.c", "-lm", "-o", str(binary)], cwd=ROOT, check=True)
        result = subprocess.run([str(binary)], cwd=ROOT, capture_output=True, text=True, check=True)
        self.assertIn("no observation leakage", result.stdout)

    def test_replay_has_three_boards_and_valid_probabilities(self):
        game = {"format": 1, "frame_count": 1, "color": "white", "outcome": 0,
                "frames": [{"ply": 0, "move": "e2e4", "learnerTurn": True,
                            "observed": "?" * 64, "actual": "-" * 64,
                            "probabilities": [[1 / 7] * 7 for _ in range(64)]}]}
        html = render(game)
        self.assertIn('id="observed"', html)
        self.assertIn('id="predicted"', html)
        self.assertIn('id="actual"', html)
        self.assertNotIn("__GAME_DATA__", html)
        game["frames"][0]["probabilities"][0][0] = 1
        with self.assertRaises(ValueError):
            render(game)


if __name__ == "__main__":
    unittest.main()
