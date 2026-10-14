import configparser
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
BINARY = ROOT / "build/evaluate_darkchess_league"


class LeagueTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        subprocess.run(["gcc", "-std=c11", "-O3", "-DPUFFER_HEADLESS", "-D_POSIX_C_SOURCE=200809L",
                        "-fopenmp", "-I.", "-Isrc", "scripts/evaluate_darkchess_league.c", "-lm", "-o", str(BINARY)],
                       cwd=ROOT, check=True, capture_output=True)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.a = self.weights("a.bin", 8, 1)
        self.b = self.weights("b.bin", 16, 2)
        self.manifest = self.root / "league.ini"
        config = configparser.ConfigParser(interpolation=None)
        config["league"] = {"id": "0" * 64, "coefficient": "0.001", "max_plies": "1000"}
        for i, (path, h, layers) in enumerate([(self.a, 8, 1), (self.b, 16, 2)]):
            config[f"opponent.anchor_{i}"] = {"weights": str(path), "hidden_size": str(h),
                                             "num_layers": str(layers), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        with self.manifest.open("w") as stream:
            config.write(stream)

    def weights(self, name, hidden, layers):
        path = self.root / name
        count = hidden * 899 + 4674 * hidden + layers * 3 * hidden * hidden
        path.write_bytes(bytes(count * 4))
        return path

    def run_match(self, *, threads=1, games=32, weights=None, check=True):
        report = self.root / f"result-{threads}.json"
        process = subprocess.run([str(BINARY), str(weights or self.a), "8", "1", str(self.manifest),
                                  str(games), "20261012", str(threads), str(report)],
                                 capture_output=True, text=True, timeout=30)
        if check:
            self.assertEqual(process.returncode, 0, process.stderr)
            return json.loads(report.read_text())
        return process

    def test_identical_behavior_scores_half_and_colors_are_balanced(self):
        result = self.run_match()
        self.assertEqual(result["score"], 0.5)
        self.assertEqual(result["league_id"], "0" * 64)
        for opponent in result["opponents"]:
            self.assertEqual(opponent["score"], 0.5)
            self.assertEqual(opponent["wins"], opponent["losses"])
            self.assertEqual(sum(opponent["white"]), 16)
            self.assertEqual(sum(opponent["black"]), 16)
            self.assertEqual(opponent["invalids"], 0)

    def test_parallel_and_serial_evaluation_match_exactly(self):
        self.assertEqual(self.run_match(threads=1), self.run_match(threads=2))

    def test_uniform_random_opponent_needs_no_weights_and_balances_colors(self):
        config = configparser.ConfigParser(interpolation=None)
        config["league"] = {"id": "0" * 64, "coefficient": "0.001", "max_plies": "1000"}
        config["opponent.random"] = {"weights": "uniform_random", "hidden_size": "8", "num_layers": "1"}
        with self.manifest.open("w") as stream:
            config.write(stream)
        result = self.run_match(games=32)
        opponent = result["opponents"][0]
        self.assertEqual(opponent["invalids"], 0)
        self.assertEqual(sum(opponent["white"]), 16)
        self.assertEqual(sum(opponent["black"]), 16)
        self.assertEqual(opponent["wins"] + opponent["draws"] + opponent["losses"], 32)

    def test_rejects_truncated_weights(self):
        path = self.root / "bad.bin"
        path.write_bytes(self.a.read_bytes()[:-4])
        self.assertNotEqual(self.run_match(weights=path, check=False).returncode, 0)

    def test_rejects_unbalanced_game_count(self):
        self.assertEqual(self.run_match(games=3, check=False).returncode, 2)


if __name__ == "__main__":
    unittest.main()
