from pathlib import Path
from types import SimpleNamespace
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import darkchess_checkpoint_league as league


def match(wins=90, draws=0, name="uniform_random"):
    losses = 100 - wins - draws
    white = [wins // 2, draws // 2, 50 - wins // 2 - draws // 2]
    black = [wins - white[0], draws - white[1], losses - white[2]]
    return {"name": name, "wins": wins, "draws": draws, "losses": losses,
            "invalids": 0, "white": white, "black": black}


class CheckpointLeagueTests(unittest.TestCase):
    def test_pool_has_four_newest_and_four_distinct_older(self):
        bots = [{"id": f"b{i}"} for i in range(20)]
        pool = league.select_pool(bots, 73)
        self.assertEqual(pool[:4], list(reversed(bots[-4:])))
        self.assertEqual(len({p["id"] for p in pool}), 8)
        self.assertTrue(all(p in bots[:-4] for p in pool[4:]))
        self.assertEqual(pool, league.select_pool(bots, 73))
        self.assertNotEqual(pool[4:], league.select_pool(bots, 74)[4:])

    def test_small_archive_uses_all_available_bots_without_duplicate_pool_entries(self):
        for n in range(1, 9):
            bots = [{"id": f"b{i}"} for i in range(n)]
            pool = league.select_pool(bots, 73)
            self.assertEqual(len(pool), n)
            self.assertEqual(pool[0], bots[-1])
            slots = league.training_slots(pool)
            self.assertEqual(len(slots), 8)
            self.assertEqual(slots[0], bots[-1])
            self.assertEqual({p["id"] for p in slots}, {p["id"] for p in bots})
            if n > 1:
                self.assertNotIn(bots[-1], slots[1:])

    def test_every_opponent_needs_ninety_percent_wins_and_draws_are_not_wins(self):
        report = {"games_per_opponent": 100, "opponents": [match(90), match(99, name="b0")]}
        self.assertTrue(league.passes(report))
        report["opponents"][0] = match(89, 11)
        self.assertFalse(league.passes(report))
        report["opponents"][0]["invalids"] = 1
        with self.assertRaises(ValueError):
            league.passes(report)

    def test_colors_and_totals_must_match(self):
        report = {"games_per_opponent": 100, "opponents": [match()]}
        report["opponents"][0]["white"][0] += 1
        with self.assertRaises(ValueError):
            league.passes(report)

    def test_freeze_preserves_weights_and_requires_fresh_confirmation(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            weights = folder / "candidate.bin"
            weights.write_bytes(b"frozen test weights")
            head = Path(str(weights) + ".recon")
            head.write_bytes(b"matching reconstruction head")
            report = {"games_per_opponent": 100, "opponents": [match()],
                      "sha256": league.digest(weights), "pool_id": "pool", "seed": 73}
            confirmation = dict(report, seed=74)
            state = {"archive": [], "threshold": 0.9, "total_steps": 1000, "seed": 73}
            with self.assertRaises(ValueError):
                league.freeze(folder, state, weights, report, report)
            league.freeze(folder, state, weights, report, confirmation)
            bot = state["archive"][0]
            self.assertEqual(bot["id"], "b0000")
            self.assertEqual(Path(bot["weights"]).read_bytes(), weights.read_bytes())
            self.assertEqual(Path(bot["weights"]).stat().st_mode & 0o222, 0)
            frozen_head = Path(bot["weights"] + ".recon")
            self.assertEqual(frozen_head.read_bytes(), head.read_bytes())
            self.assertEqual(frozen_head.stat().st_mode & 0o222, 0)
            self.assertEqual(state["pool"], ["b0000"])
            with self.assertRaises(ValueError):
                league.freeze(folder, state, weights, report, confirmation)

    def test_weak_confirmation_never_freezes(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            state = {"archive": [], "pool": [], "threshold": 0.9, "checks": 0,
                     "seed": 73, "probe_games": 100, "confirmation_games": 100}
            good = {"games_per_opponent": 100, "opponents": [match(95)]}
            bad = {"games_per_opponent": 100, "opponents": [match(89)]}
            with patch.object(league, "evaluate", side_effect=[good, bad]), patch.object(league, "freeze") as freeze:
                league.check_candidate(folder, state, folder / "weights.bin")
                freeze.assert_not_called()

    def test_training_keeps_initial_weights_and_disables_selfplay_pool_mutation(self):
        state = {"archive": [{"id": "b0000"}], "latest_weights": "/saved/checkpoint.bin",
                 "runs": 2, "hidden": 512, "layers": 4, "seed": 73}
        command = league.train_command(Path("/league"), state, 12582912)
        self.assertIn("--base.load_model_path=/saved/checkpoint.bin", command)
        self.assertIn("--selfplay.opp_timeout_steps=0", command)
        self.assertIn("--env.random_opponent_percent=0.1", command)
        self.assertIn("--base.async=0", command)
        self.assertIn("--auxiliary.board_reconstruction=0", command)

    def test_reconstruction_lambda_persists_and_cannot_change_within_a_league(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            weights = folder / "initial.bin"
            weights.write_bytes(b"initial policy")
            (folder / "STOP").touch()  # Exercise registry/resume without launching training.
            args = SimpleNamespace(state=folder, initial_weights=weights,
                                   initial_steps=0, reconstruction_lambda=0.1)
            self.assertEqual(league.run(args), 0)
            state = league.load(folder)
            self.assertEqual(state["reconstruction_enabled"], 1)
            self.assertEqual(state["reconstruction_lambda"], 0.1)
            command = league.train_command(folder, state, 12582912)
            self.assertIn("--auxiliary.board_reconstruction=1", command)
            self.assertIn("--train.reconstruction_lambda=0.1", command)
            args.reconstruction_lambda = 0.2
            with self.assertRaisesRegex(ValueError, "separate league state"):
                league.run(args)
            args.reconstruction_lambda = None
            self.assertEqual(league.run(args), 0)
            self.assertEqual(league.load(folder)["reconstruction_lambda"], 0.1)


if __name__ == "__main__":
    unittest.main()
