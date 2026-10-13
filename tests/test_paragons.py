"""Archive retention, per-opponent promotion, old/new encodings and IPC."""
from array import array
import configparser
import ctypes
import json
import math
import os
from pathlib import Path
import random
import signal
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import darkchess_paragons as cycles
import evaluate_darkchess_paragons as matches
from convert_darkchess_policy import convert, fp32
from qualify_darkchess_paragons import validate_initialization, optimizer_updates_per_rollout
from promotion_confidence import binomial_lower, confirmation_confidence


class ParagonTests(unittest.TestCase):
    def setUp(self):
        small_policy = patch.object(cycles, "POLICY_HIDDEN", 8)
        small_policy.start()
        self.addCleanup(small_policy.stop)
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.cycle = cycles.Cycle(self.root / "state", self.root / "archive", initialization="hero", teacher="none")

    def model(self, index, observations=899):
        folder = self.root / f"model{index}"
        folder.mkdir(exist_ok=True)
        count = 8 * (observations + 4674) + 3 * 8 * 8
        weights = folder / "weights.bin"
        values = array("f", [0] * count)
        # A different value-head weight distinguishes model hashes without
        # changing the (uniform) policy used in the paired-game test.
        values[8 * observations + 4673 * 8] = index * 0.001
        weights.write_bytes(values.tobytes())
        config = folder / "config.ini"
        config.write_text(f"[base]\nenv_name=darkchess\nobservation_size={observations}\n[policy]\nhidden_size=8\nnum_layers=1\n[train]\nlearning_rate=0.001\ngamma=0.99\n")
        return {"run_id": f"sweep_100_{index:04d}", "hidden": 8, "layers": 1,
                "observation_size": observations, "weights": str(weights), "config": str(config),
                "weights_sha256": matches.digest(weights)}

    def state(self, count=4):
        paragons = [self.cycle.freeze(self.model(i), i, "initial opponent") for i in range(count)]
        state = {"format": 1, "cycle": 0, "threshold": 0.9, "paragons": paragons,
                 "hero_id": paragons[-1]["paragon_id"], "promotions": [], "retention": "all",
                 "games_per_opponent": 4, "confirmation_games_per_opponent": 200,
                 "threads": 1, "seed": 73, "entropy_schedule": "beta0 / (1 + epoch)^beta_alpha"}
        matches.atomic_json(self.cycle.registry, state)
        return state

    def confirmation(self, state, row, scores):
        _, _, manifest = self.cycle.manifest(state)
        opponents = []
        games = state["confirmation_games_per_opponent"]
        for p, score in zip(state["paragons"], scores):
            wins = round(score * games)
            white = wins // 2
            black = wins - white
            opponents.append({"paragon_id": p["paragon_id"], "weights_sha256": p["weights_sha256"],
                              "wins": wins, "draws": 0, "losses": games-wins, "score": wins/games,
                              "invalids": 0, "white": [white, 0, games//2-white], "black": [black, 0, games//2-black]})
        return manifest, {"league_id": manifest["id"], "candidate_sha256": row["weights_sha256"],
                          "games_per_opponent": games, "opponents": opponents,
                          "minimum_score": min(scores), "mean_score": sum(scores)/len(scores),
                          "hero_score": scores[-1]}

    def test_high_average_cannot_hide_a_weak_opponent(self):
        state, row = self.state(), self.model(10)
        manifest, report = self.confirmation(state, row, [1, 1, 1, 0.85])
        self.assertGreater(report["mean_score"], 0.9)
        self.assertFalse(self.cycle.promote(row, state, manifest, report, self.root / "proof.json"))
        self.assertEqual(len(self.cycle.load()["paragons"]), 4)

    def test_raw_ninety_percent_does_not_pass_confidence_gate(self):
        state, row = self.state(), self.model(10)
        manifest, report = self.confirmation(state, row, [0.9] * 4)
        evidence = confirmation_confidence(report, state["threshold"])
        self.assertLess(evidence["minimum_lower_bound"], 0.9)
        self.assertFalse(self.cycle.promote(row, state, manifest, report, self.root / "proof.json"))

    def test_binomial_bounds_known_values_and_color_consistency(self):
        self.assertEqual(binomial_lower(0, 20, 0.05), 0)
        self.assertAlmostEqual(binomial_lower(20, 20, 0.05), 0.05 ** (1/20))
        # P(X>=1) = 1-(1-p)^10; invert that exact tail.
        self.assertAlmostEqual(binomial_lower(1, 10, 0.05), 1 - 0.95 ** 0.1, places=12)
        self.assertLess(binomial_lower(90, 100, 0.005), binomial_lower(90, 100, 0.05))
        state, row = self.state(), self.model(10)
        _, report = self.confirmation(state, row, [1] * 4)
        self.assertTrue(confirmation_confidence(report, 0.9)["passed"])
        report["opponents"][0]["white"] = [99, 1, 0]
        with self.assertRaisesRegex(ValueError, "Color outcomes"):
            confirmation_confidence(report, 0.9)

    def test_concurrent_conversion_has_no_temporary_file_race(self):
        from concurrent.futures import ThreadPoolExecutor
        source = self.model(10, 901)["weights"]
        output = self.root / "converted.bin"
        with ThreadPoolExecutor(max_workers=8) as executor:
            results = list(executor.map(lambda _: convert(source, output, 8, 1), range(16)))
        self.assertEqual({result["weights_sha256"] for result in results}, {matches.digest(output)})
        self.assertEqual(list(self.root.glob("converted.bin.tmp.*")), [])
        with self.assertRaisesRegex(ValueError, "different converted"):
            convert(self.model(11, 901)["weights"], output, 8, 1)

    def test_drain_during_child_launch_is_forwarded(self):
        self.state()
        handlers, signals = {}, []
        class Child:
            def poll(self): return 0 if signals else None
            def send_signal(self, sig): signals.append(sig)
            def wait(self):
                self_test.assertEqual(signals, [signal.SIGUSR1])
                return 0
        self_test = self
        def launch(*args, **kwargs):
            handlers[signal.SIGUSR1](signal.SIGUSR1, None)
            return Child()
        with patch.object(cycles.signal, "signal", lambda sig, callback: handlers.update({sig: callback})), \
             patch.object(cycles.subprocess, "Popen", launch):
            self.assertEqual(self.cycle.run(60), 0)

    def test_native_pending_drain_precedes_cuda_initialization(self):
        native = ROOT / "build" / cycles.TRAINER_NAME
        if not native.exists(): self.skipTest("Build the native trainer first")
        code = "import os,signal,sys; signal.pthread_sigmask(signal.SIG_BLOCK,{signal.SIGUSR1}); os.kill(os.getpid(),signal.SIGUSR1); os.execv(sys.argv[1],[sys.argv[1],'sweep'])"
        result = subprocess.run([sys.executable, "-c", code, str(native)], cwd=ROOT,
                                capture_output=True, text=True, timeout=15)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("drained before initialization", result.stdout)
        request = self.root / "allocation-drain"
        request.touch()
        result = subprocess.run([str(native), "sweep", f"--sweep.drain_file={request}"], cwd=ROOT,
                                capture_output=True, text=True, timeout=15)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("drained before initialization", result.stdout)

    def test_persistent_drain_prevents_controller_startup(self):
        self.state()
        request = self.root / "drain"; request.touch()
        for cls, gpus in ((cycles.Cycle, 1), (cycles.PairedCycle, 6)):
            controller = cls(self.cycle.directory, self.cycle.archive, gpus=gpus, drain_file=request)
            with patch.object(cycles.signal, "signal"), patch.object(cycles.subprocess, "Popen") as launch:
                self.assertEqual(controller.run(60), 0)
                launch.assert_not_called()

    def test_paired_search_uses_disjoint_devices_and_independent_histories(self):
        self.state()
        paired = cycles.PairedCycle(self.cycle.directory, self.cycle.archive, gpus=6)
        launches, children = [], []
        class Child:
            stopped = False
            def poll(self): return 0 if self.stopped else None
            def send_signal(self, sig): self.stopped = True
            def wait(self): return 0
        def launch(command, **kwargs):
            values = dict(arg[2:].split("=", 1) for arg in command[2:])
            launches.append((values, kwargs["env"]["CUDA_VISIBLE_DEVICES"]))
            child = Child(); children.append(child)
            if len(children) == 2: (self.cycle.directory / "STOP").touch()
            return child
        with patch.dict(os.environ, CUDA_VISIBLE_DEVICES="7,2,5,0,1,3"), \
             patch.object(cycles.signal, "signal"), patch.object(cycles.subprocess, "Popen", launch):
            self.assertEqual(paired.run(60), 0)
        self.assertEqual([row[1] for row in launches], ["7,2,5", "0,1,3"])
        self.assertEqual([row[0]["sweep.gpus"] for row in launches], ["3", "3"])
        self.assertEqual([row[0]["teacher.enabled"] for row in launches], ["1", "0"])
        self.assertTrue(all(row[0]["base.load_model_path"] == "None" for row in launches))
        self.assertNotEqual(launches[0][0]["sweep.resume_dir"], launches[1][0]["sweep.resume_dir"])
        self.assertEqual(len(paired.load()["paragons"]), 4)

    def test_promotion_retains_every_paragon_and_changes_cycle_identity(self):
        state, row = self.state(), self.model(10)
        old_ids = [p["paragon_id"] for p in state["paragons"]]
        manifest, report = self.confirmation(state, row, [1]*4)
        self.assertTrue(self.cycle.promote(row, state, manifest, report, self.root / "proof.json"))
        current = self.cycle.load()
        self.assertEqual(current["cycle"], 1)
        self.assertEqual([p["paragon_id"] for p in current["paragons"][:4]], old_ids)
        self.assertEqual(current["hero_id"], current["paragons"][-1]["paragon_id"])
        self.assertNotEqual(self.cycle.manifest(current)[2]["id"], manifest["id"])
        args = self.cycle.arguments(current, 500)
        self.assertIn("--train.entropy_schedule=power_law", args)
        self.assertIn("--sweep.max_runs=0", args)
        self.assertIn("--sweep.stop_score=0.9", args)
        self.assertIn("--train.gamma=1", args)
        self.assertIn("--sweep.train.gamma.enabled=0", args)
        self.assertIn(f"--selfplay.eval_paragon_binary={cycles.ROOT / 'scripts/evaluate_darkchess_paragons_gpu.py'}", args)
        self.assertIs(self.cycle.evaluate, matches.evaluate_gpu)

    def test_fixed_discount_keeps_legacy_search_results_separate(self):
        state = self.state()
        legacy = self.cycle.directory / "cycles/cycle_0000/darkchess"
        legacy.mkdir(parents=True)
        (legacy / "sweep_old.ini").write_text("historical tuned-discount observation\n")
        directory, _, _ = self.cycle.manifest(state)
        self.assertNotEqual(directory / "darkchess", legacy)
        self.assertIn(f"--sweep.resume_dir={directory / 'darkchess'}", self.cycle.arguments(state, 60))
        self.assertEqual((legacy / "sweep_old.ini").read_text(), "historical tuned-discount observation\n")
        self.assertEqual(list((directory / "darkchess").glob("*.ini")), [])

    def test_random_initialization_has_fresh_history_and_ignores_hero_weights(self):
        state = self.state()
        old_directory, _, old_manifest = self.cycle.manifest(state)
        history = old_directory / "darkchess/sweep_previous.ini"
        history.write_text("preserved warm-start search\n")
        fresh = cycles.Cycle(self.cycle.directory, self.cycle.archive, gpus=6, teacher="none")
        self.assertEqual(fresh.initialization, "random")
        with patch.object(cycles, "POLICY_HIDDEN", 512), \
             patch.object(cycles, "convert", side_effect=AssertionError("must not convert hero")), \
             patch.object(cycles, "widen", side_effect=AssertionError("must not widen hero")):
            args = dict(arg[2:].split("=", 1) for arg in fresh.arguments(state, 60))
        self.assertEqual(args["base.load_model_path"], "None")
        self.assertEqual(args["base.seed"], "73")
        self.assertEqual(args["policy.hidden_size"], "512")
        self.assertEqual(args["policy.num_layers"], "4")
        self.assertEqual(args["train.learning_rate"], "0.003")
        self.assertEqual(args["train.gae_lambda"], "0.95")
        self.assertEqual(args["sweep.gpus"], "6")
        self.assertEqual(args["selfplay.eval_paragon_id"], old_manifest["id"])
        self.assertNotEqual(args["sweep.resume_dir"], str(old_directory / "darkchess"))
        self.assertTrue(Path(args["base.log_dir"]).name.endswith("_random"))
        self.assertEqual(list(Path(args["sweep.resume_dir"]).glob("*.ini")), [])
        self.assertEqual(history.read_text(), "preserved warm-start search\n")
        self.assertEqual(fresh.load()["hero_id"], state["hero_id"])

    def test_random_qualification_rejects_checkpoint_load_and_zero_added_features(self):
        config = configparser.ConfigParser(interpolation=None)
        config["base"] = {"load_model_path": "None", "seed": "73"}
        config["policy"] = {"hidden_size": "128", "num_layers": "1"}
        count = 128 * (899 + 4674) + 3 * 128 * 128
        values = array("f", [0.01]) * count
        initial = self.root / "initial.bin"; initial.write_bytes(values.tobytes())
        self.assertEqual(validate_initialization(config, initial, "random"), matches.digest(initial))
        config["base"]["load_model_path"] = str(initial)
        with self.assertRaisesRegex(ValueError, "must not load"):
            validate_initialization(config, initial, "random")
        config["base"]["load_model_path"] = "None"
        config["base"]["seed"] = "74"
        with self.assertRaisesRegex(ValueError, "fixed seed"):
            validate_initialization(config, initial, "random")
        config["base"]["seed"] = "73"
        for row in range(4674):
            start = 128 * 899 + row * 128 + 64
            values[start:start+64] = array("f", [0]) * 64
        initial.write_bytes(values.tobytes())
        with self.assertRaisesRegex(ValueError, "full-width decoder"):
            validate_initialization(config, initial, "random")

    def test_optimizer_count_accounts_for_two_learners_on_selfplay_boards(self):
        config = configparser.ConfigParser(interpolation=None)
        config.read([ROOT / "config/default.ini", ROOT / "config/darkchess.ini"])
        self.assertEqual(optimizer_updates_per_rollout(config), 12)
        config["vec"]["total_agents"] = "1024"
        config["train"]["minibatch_size"] = "4096"
        self.assertEqual(optimizer_updates_per_rollout(config), 12)
        config["vec"]["hist_policy_percent"] = "1"
        self.assertEqual(optimizer_updates_per_rollout(config), 8)
        config["vec"]["hist_policy_percent"] = "0"
        self.assertEqual(optimizer_updates_per_rollout(config), 16)

    def test_teacher_is_separate_from_random_student_and_tunes_kl_strength(self):
        state = self.state()
        hero = state["paragons"][-1]
        original_hash = matches.digest(hero["weights"])
        cycle = cycles.Cycle(self.cycle.directory, self.cycle.archive, gpus=6)
        with patch.object(cycles, "POLICY_HIDDEN", 512):
            args = dict(arg[2:].split("=", 1) for arg in cycle.arguments(state, 60))
        self.assertEqual(args["base.load_model_path"], "None")
        self.assertEqual(args["base.rollout_layout_version"], "2")
        self.assertEqual(args["policy.hidden_size"], "512")
        self.assertEqual(args["teacher.enabled"], "1")
        self.assertEqual(args["teacher.hidden_size"], str(hero["hidden"]))
        self.assertEqual(args["teacher.num_layers"], str(hero["layers"]))
        self.assertEqual(matches.digest(args["teacher.model_path"]), args["teacher.weights_sha256"])
        self.assertEqual(matches.digest(hero["weights"]), original_hash)
        self.assertEqual(args["sweep.train.teacher_coef0.enabled"], "1")
        self.assertEqual(args["sweep.train.teacher_alpha.enabled"], "1")
        self.assertIn("_mask64_long_ply10000_random_teacher", args["sweep.resume_dir"])
        plain = cycles.Cycle(self.cycle.directory, self.cycle.archive, teacher="none")
        self.assertNotEqual(plain.manifest(state)[0], cycle.manifest(state)[0])
        config = configparser.ConfigParser(interpolation=None)
        config.read(ROOT / "config/darkchess.ini")
        self.assertEqual(config["sweep.train.teacher_coef0"]["distribution"], "log_normal")
        self.assertEqual(config.getfloat("sweep.train.teacher_coef0", "min"), 0.0001)
        self.assertEqual(config.getfloat("sweep.train.teacher_coef0", "max"), 1)
        self.assertGreater(config.getfloat("sweep.train.teacher_alpha", "min"), 0)

    def test_controller_expands_training_policy_and_preserves_archived_hero(self):
        state = self.state()
        hero = state["paragons"][-1]
        old_hash = matches.digest(hero["weights"])
        with patch.object(cycles, "POLICY_HIDDEN", 32):
            args = dict(arg[2:].split("=", 1) for arg in self.cycle.arguments(state, 60))
        self.assertEqual(args["policy.hidden_size"], "32")
        self.assertEqual(args["vec.total_agents"], "8192")
        self.assertEqual(args["train.minibatch_size"], "32768")
        self.assertEqual(args["base.checkpoint_interval"], "12")
        self.assertEqual(Path(args["base.load_model_path"]).stat().st_size,
                         4 * (32 * (899 + 4674) + 3 * 32 * 32))
        self.assertEqual(matches.digest(hero["weights"]), old_hash)
        self.assertEqual(self.cycle.load()["hero_id"], hero["paragon_id"])
        self.assertEqual(len(self.cycle.load()["paragons"]), 4)

    def test_missing_paragon_cannot_qualify(self):
        state, row = self.state(), self.model(10)
        manifest, report = self.confirmation(state, row, [1]*4)
        report["opponents"].pop()
        with self.assertRaisesRegex(ValueError, "every archived"):
            self.cycle.promote(row, state, manifest, report, self.root / "proof.json")

    def test_archive_larger_than_eight_and_mixed_observation_formats(self):
        opponents = []
        for i in range(10):
            p = self.model(i, 901 if i % 2 else 899)
            p["paragon_id"] = f"p{i:04d}"
            opponents.append(p)
        manifest = matches.make_manifest(opponents, "p0009")
        path = self.root / "manifest.json"; matches.atomic_json(path, manifest)
        row = self.model(11)
        report = matches.evaluate(row["weights"], 8, 1, path, 4, 73, 2, self.root / "result.json")
        self.assertEqual(len(report["opponents"]), 10)
        self.assertEqual(report["total_games"], 40)
        self.assertEqual(report["minimum_score"], 0.5)
        self.assertEqual(report["hero_score"], 0.5)

    def test_beta_input_conversion_preserves_encoder_and_later_weights(self):
        rng = random.Random(91)
        count = 8 * (901 + 4674) + 3 * 8 * 8
        old = array("f", [rng.uniform(-0.1, 0.1) for _ in range(count)])
        source, target = self.root / "old.bin", self.root / "new.bin"
        source.write_bytes(old.tobytes())
        convert(source, target, 8, 1)
        new = array("f"); new.frombytes(target.read_bytes())
        self.assertEqual(new[8*899:], old[8*901:])
        beta = fp32(0.001); log_beta = fp32(math.log(beta))
        for _ in range(10):
            observation = [rng.uniform(-1, 1) for _ in range(898)] + [1]
            legacy = observation + [log_beta, beta]
            for row in range(8):
                a = sum(x*y for x, y in zip(old[row*901:(row+1)*901], legacy))
                b = sum(x*y for x, y in zip(new[row*899:(row+1)*899], observation))
                self.assertAlmostEqual(a, b, delta=1e-7)

    def test_python_summary_matches_native_abi(self):
        source = self.root / "abi.c"
        source.write_text('#include <stdio.h>\n#include <stddef.h>\n#include "ocean/darkchess/paragon_result.h"\nint main(void){printf("%zu %zu %zu\\n",sizeof(DCParagonResult),offsetof(DCParagonResult,minimum),offsetof(DCParagonResult,hero));}\n')
        subprocess.run(["gcc", "-I", str(ROOT), str(source), "-o", str(self.root / "abi")], check=True)
        values = list(map(int, subprocess.check_output([str(self.root / "abi")], text=True).split()))
        self.assertEqual(values, [ctypes.sizeof(matches.ParagonResult), matches.ParagonResult.minimum.offset, matches.ParagonResult.hero.offset])

    def test_controller_promotes_and_starts_fresh_searches_automatically(self):
        self.state()
        self.cycle.gpus = 6
        launches = []

        def evaluation(weights, hidden, layers, manifest, games, seed, threads, report_path):
            state = self.cycle.load()
            row = {"weights_sha256": matches.digest(weights)}
            _, report = self.confirmation(state, row, [1] * len(state["paragons"]))
            matches.atomic_json(report_path, report)
            return report

        def launch(command, **kwargs):
            values = dict(arg[2:].split("=", 1) for arg in command[2:])
            launches.append(values)
            if len(launches) == 3:
                (self.cycle.directory / "STOP").touch()
            else:
                run = f"sweep_1000_{len(launches):04d}"
                row = self.model(10 + len(launches))
                folder = Path(values["base.checkpoint_dir"]) / "darkchess" / run
                folder.mkdir(parents=True)
                (folder / "0000000001000000.bin").write_bytes(Path(row["weights"]).read_bytes())
                config = configparser.ConfigParser(interpolation=None)
                config["base"] = {"run_id": run, "checkpoint_dir": values["base.checkpoint_dir"],
                                  "env_name": "darkchess", "observation_size": "899"}
                config["policy"] = {"hidden_size": "8", "num_layers": "1"}
                config["train"] = {"learning_rate": "0.001"}
                config["selfplay"] = {"eval_paragon_id": values["selfplay.eval_paragon_id"]}
                config["metrics"] = {cycles.METRIC: "0.95"}
                target = Path(values["base.log_dir"]) / "darkchess" / (run + ".ini")
                with target.open("w") as stream:
                    config.write(stream)

            class Child:
                def wait(self): return 0
                def poll(self): return 0
            return Child()

        self.cycle.evaluate = evaluation
        with patch.object(cycles, "ROOT", self.root), patch.object(cycles.subprocess, "Popen", launch), patch.object(cycles.signal, "signal"):
            self.assertEqual(self.cycle.run(60), 0)
        state = self.cycle.load()
        self.assertEqual(state["cycle"], 2)
        self.assertEqual(len(state["paragons"]), 6)
        self.assertEqual(len(launches), 3)
        self.assertEqual(len({x["selfplay.eval_paragon_id"] for x in launches}), 3)
        self.assertEqual(len({x["base.load_model_path"] for x in launches}), 3)
        self.assertEqual(len({x["sweep.resume_dir"] for x in launches}), 3)
        self.assertTrue(all(x["sweep.gpus"] == "6" and x["train.gpus"] == "1" for x in launches))
        self.assertTrue(all(x["train.gamma"] == "1" and x["sweep.train.gamma.enabled"] == "0" for x in launches))
        status = json.loads((self.cycle.directory / "status.json").read_text())
        self.assertEqual(status["parallel_trials"], 6)
        self.assertEqual(status["gpu_count"], 6)
        self.assertEqual(status["fixed_parameters"]["gamma"], 1)
        self.assertEqual(status["fixed_parameters"]["total_agents"], 8192)
        self.assertEqual(status["fixed_parameters"]["minibatch_size"], 32768)
        self.assertEqual(status["evaluation_backend"], "cuda_fp32")

    def test_native_resume_rejects_changed_pool_parent_or_encoding(self):
        source = self.root / "resume.c"
        source.write_text('#include "src/sweep_resume.h"\n'
            'int compatible(const char* a,const char* b){Ini old={0},current={0};'
            'puf_ini_load_file(&old,a);puf_ini_load_file(&current,b);'
            'SweepParam p[]={{"train","total_timesteps"},{"train","learning_rate"},'
            '{"train","gae_lambda"},{"train","beta0"},{"train","beta_alpha"}};'
            'float values[5],score,cost;int result=sweep_history_read(&old,&current,p,5,'
            '"selfplay/paragon_min_score",values,&score,&cost);'
            'puf_ini_free(&old);puf_ini_free(&current);return result;}\n')
        binary = self.root / "resume.so"
        subprocess.run(["gcc", "-shared", "-fPIC", "-I", str(ROOT), str(source), "-lm", "-o", str(binary)], check=True)
        native = ctypes.CDLL(str(binary))
        native.compatible.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
        native.compatible.restype = ctypes.c_int
        config = configparser.ConfigParser(interpolation=None)
        config.read([ROOT / "config/default.ini", ROOT / "config/darkchess.ini"])
        config["selfplay"].update(eval_paragon_games="256", eval_paragon_id="1"*64)
        config["base"]["load_model_path"] = "/tmp/hero.bin"
        config["metrics"] = {cycles.METRIC: "0.91", "uptime": "12"}
        old, current = self.root / "old.ini", self.root / "current.ini"
        with old.open("w") as stream: config.write(stream)
        current.write_bytes(old.read_bytes())
        call = lambda: native.compatible(str(old).encode(), str(current).encode())
        self.assertEqual(call(), 1)
        # Moving the same optimization problem to six GPUs preserves the
        # existing single-GPU observations and their scores.
        parallel = configparser.ConfigParser(interpolation=None); parallel.read(old)
        parallel["sweep"]["gpus"] = "6"
        with current.open("w") as stream: parallel.write(stream)
        self.assertEqual(call(), 1)
        # CPU and CUDA implement the same FP32 matches; moving inference does
        # not discard completed observations or reset the Protein search.
        parallel["selfplay"]["eval_paragon_binary"] = "scripts/evaluate_darkchess_paragons_gpu.py"
        with current.open("w") as stream: parallel.write(stream)
        self.assertEqual(call(), 1)
        for section, key, value in [("selfplay", "eval_paragon_id", "2"*64),
                                    ("base", "load_model_path", "/tmp/other.bin"),
                                    ("base", "load_model_path", "None"),
                                    ("base", "observation_size", "901"),
                                    ("train", "entropy_schedule", "constant"),
                                    ("vec", "total_agents", "1024"),
                                    ("train", "minibatch_size", "4096"),
                                    ("train", "horizon", "128"),
                                    ("env", "max_plies", "1000"),
                                    ("base", "checkpoint_interval", "100")]:
            changed = configparser.ConfigParser(interpolation=None);changed.read(old)
            changed[section][key] = value
            with current.open("w") as stream: changed.write(stream)
            self.assertEqual(call(), -1, (section, key))
        with current.open("w") as stream: config.write(stream)
        for mode in ("different_fixed_value", "tuned", "missing_enabled"):
            changed = configparser.ConfigParser(interpolation=None)
            changed.read_dict(config)
            if mode == "different_fixed_value":
                changed["train"]["gamma"] = "0.99"
            elif mode == "tuned":
                changed["sweep.train.gamma"]["enabled"] = "1"
            else:
                del changed["sweep.train.gamma"]["enabled"]
            with old.open("w") as stream: changed.write(stream)
            self.assertEqual(call(), -1, mode)

        # A new layout or a different teacher cannot inherit old objective data.
        teacher = configparser.ConfigParser(interpolation=None); teacher.read_dict(config)
        teacher["base"]["rollout_layout_version"] = "2"
        teacher["teacher"].update(enabled="1", model_path="/tmp/p4.bin", weights_sha256="1"*64)
        with old.open("w") as stream: teacher.write(stream)
        with current.open("w") as stream: teacher.write(stream)
        self.assertEqual(call(), 1)
        for section, key, value in [("base", "rollout_layout_version", "0"),
                                   ("teacher", "enabled", "0"),
                                   ("teacher", "model_path", "/tmp/different.bin"),
                                   ("teacher", "weights_sha256", "2"*64),
                                   ("teacher", "hidden_size", "128"),
                                   ("teacher", "num_layers", "2")]:
            changed = configparser.ConfigParser(interpolation=None);changed.read_dict(teacher)
            changed[section][key] = value
            with old.open("w") as stream: changed.write(stream)
            self.assertEqual(call(), -1, (section, key))


if __name__ == "__main__":
    unittest.main()
