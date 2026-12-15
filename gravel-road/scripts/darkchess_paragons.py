#!/usr/bin/python3
"""Persistent self-play tuning cycles with an append-only paragon archive."""
import argparse
import configparser
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import json
import math
import os
from pathlib import Path
import secrets
import shutil
import signal
import subprocess
import time

from convert_darkchess_policy import convert
from evaluate_darkchess_paragons import atomic_json, digest, evaluate_gpu, make_manifest, validate_manifest
from widen_darkchess_policy import widen
from promotion_confidence import confirmation_confidence

ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / "logs/darkchess_paragons"
ARCHIVE = ROOT / "paragons/darkchess"
METRIC = "selfplay/paragon_min_score"
POLICY_HIDDEN = 512
POLICY_LAYERS = 4
INITIALIZATION = "random"
INITIALIZATION_SEED = 73
TEACHER = "hero"
TOTAL_AGENTS = 8192
MINIBATCH_SIZE = 32768
HORIZON = 64
CHECKPOINT_INTERVAL = max(1, 6553600 // (TOTAL_AGENTS * HORIZON))
BASE_SEARCH_PROFILE = "gamma1_h512_a8192_m32768_mask64_long_ply10000"
TRAINER_NAME = "puffer_darkchess_paragons_long"
CUDA_TEST_NAME = "test_darkchess_paragons_long_cuda"


def search_profile(initialization=INITIALIZATION, teacher=TEACHER):
    if initialization not in ("random", "hero"):
        raise ValueError("Initialization must be random or hero")
    if teacher not in ("hero", "none"):
        raise ValueError("Teacher must be hero or none")
    return (BASE_SEARCH_PROFILE + ("_random" if initialization == "random" else "")
            + ("_teacher" if teacher == "hero" else ""))


SEARCH_PROFILE = search_profile()


@contextmanager
def blocked_sweep_signals():
    # Child inherits blocked USR1 until its native handler is installed. The
    # parent restores its mask only after registering the child with handlers.
    old = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGUSR1})
    try:
        yield
    finally:
        signal.pthread_sigmask(signal.SIG_SETMASK, old)


def cycle_name(state, initialization=INITIALIZATION, teacher=TEACHER):
    # Keep different training shapes in separate searches. All historical
    # results and immutable opponent archives remain available.
    return f'cycle_{state["cycle"]:04d}_{search_profile(initialization, teacher)}'


def now():
    return datetime.now(timezone.utc).isoformat()


def candidate(config_path):
    config_path = Path(config_path).resolve()
    config = configparser.ConfigParser(interpolation=None)
    config.read(config_path)
    run = config["base"]["run_id"]
    folder = ROOT / config["base"]["checkpoint_dir"] / "darkchess" / run
    weights = sorted(folder.glob("*.bin"))
    if not weights:
        raise ValueError("No completed checkpoint for " + run)
    row = {"run_id": run, "config": str(config_path), "weights": str(weights[-1].resolve()),
           "hidden": config.getint("policy", "hidden_size"), "layers": config.getint("policy", "num_layers"),
           "observation_size": config.getint("base", "observation_size", fallback=901)}
    expected = 4 * (row["hidden"] * (row["observation_size"] + 4674) + row["layers"] * 3 * row["hidden"]**2)
    if row["observation_size"] not in (899, 901) or weights[-1].stat().st_size != expected:
        raise ValueError("Candidate shape or observation format does not match its checkpoint")
    row["weights_sha256"] = digest(weights[-1])
    return row


def freeze_copy(source, target):
    source, target = Path(source), Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if digest(source) != digest(target):
            raise ValueError("An immutable artifact already has different contents: " + str(target))
        return
    temporary = target.with_name(target.name + f".tmp.{os.getpid()}")
    shutil.copyfile(source, temporary)
    with temporary.open("rb") as stream:
        os.fsync(stream.fileno())
    temporary.chmod(0o444)
    temporary.replace(target)


class Cycle:
    def __init__(self, state=STATE, archive=ARCHIVE, evaluator=evaluate_gpu, gpus=1,
                 initialization=INITIALIZATION, teacher=TEACHER, drain_file=None):
        if not isinstance(gpus, int) or gpus < 1:
            raise ValueError("GPU count must be a positive integer")
        self.gpus = gpus
        search_profile(initialization, teacher)
        self.initialization = initialization
        self.teacher = teacher
        self.drain_file = Path(drain_file).resolve() if drain_file else None
        self.directory, self.archive, self.evaluate = Path(state).resolve(), Path(archive).resolve(), evaluator
        self.registry = self.directory / "registry.json"
        self.directory.mkdir(parents=True, exist_ok=True)

    def stop_requested(self):
        return (self.directory / "STOP").exists() or (self.drain_file is not None and self.drain_file.exists())

    def load(self):
        state = json.loads(self.registry.read_text())
        if state["format"] != 1 or not 0 < state["threshold"] <= 1:
            raise ValueError("Invalid paragon registry")
        validate_manifest(make_manifest(state["paragons"], state["hero_id"]))
        return state

    def freeze(self, row, index, role):
        row = dict(row)
        if digest(row["weights"]) != row["weights_sha256"]:
            raise ValueError("Candidate changed while being promoted")
        label = f"p{index:04d}"
        folder = self.archive / (label + "-" + row["weights_sha256"][:12])
        freeze_copy(row["weights"], folder / "weights.bin")
        freeze_copy(row["config"], folder / "config.ini")
        row.update(paragon_id=label, source_weights=row["weights"], source_config=row["config"],
                   weights=str(folder / "weights.bin"), config=str(folder / "config.ini"), role=role,
                   archived_at_utc=now())
        atomic_json(folder / "metadata.json", row)
        return row

    def manifest(self, state):
        directory = self.directory / "cycles" / cycle_name(state, self.initialization, self.teacher)
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "darkchess").mkdir(exist_ok=True)
        manifest = make_manifest(state["paragons"], state["hero_id"])
        path = directory / "manifest.json"
        if path.exists():
            old = json.loads(path.read_text())
            if old["id"] != manifest["id"]:
                raise ValueError("A cycle cannot change its opponent pool")
        else:
            atomic_json(path, manifest)
        return directory, path, manifest

    def bootstrap(self, old_league, candidate_config, threshold=0.9):
        if self.registry.exists():
            state = self.load()
            if candidate_config and state["cycle"] == 0:
                self.confirm(candidate(candidate_config), state, seed=137421906)
            return self.load()
        if not 0 < threshold <= 1:
            raise ValueError("Threshold must be in (0, 1]")
        old = json.loads(Path(old_league).read_text())
        if digest(old["manifest"]) != old["manifest_sha256"]:
            raise ValueError("Original league manifest changed")
        paragons = []
        for row in old["anchors"]:
            parsed = candidate(row["config"])
            parsed["weights"] = row["frozen_weights"]
            if parsed["weights_sha256"] != row["weights_sha256"]:
                raise ValueError("Original anchor differs from its frozen copy")
            paragons.append(self.freeze(parsed, len(paragons), "initial opponent"))
        # The most recently trained initial anchor is the first reference hero.
        hero = max(paragons, key=lambda p: p["run_id"])["paragon_id"]
        state = {"format": 1, "created_at_utc": now(), "threshold": threshold, "cycle": 0,
                 "games_per_opponent": 256, "confirmation_games_per_opponent": 2048,
                 "threads": 4, "seed": 20261013, "hero_id": hero,
                 "paragons": paragons, "promotions": [], "retention": "all",
                 "entropy_schedule": "beta0 / (1 + epoch)^beta_alpha", "observation_size": 899}
        atomic_json(self.registry, state)
        if candidate_config:
            self.confirm(candidate(candidate_config), state, seed=137421906)
        return self.load()

    def confirm(self, row, state, seed=None):
        directory, manifest_path, manifest = self.manifest(state)
        key = row["weights_sha256"]
        report_path = directory / "confirmations" / (key + ".json")
        request_path = report_path.with_suffix(".request.json")
        if request_path.exists():
            request = json.loads(request_path.read_text())
            if request["league_id"] != manifest["id"] or request["candidate_sha256"] != key:
                raise ValueError("Confirmation request changed")
        else:
            request = {"league_id": manifest["id"], "candidate_sha256": key,
                       "seed": secrets.randbelow(2**31 - 808) if seed is None else seed,
                       "requested_at_utc": now()}
            atomic_json(request_path, request)
        if report_path.exists():
            report = json.loads(report_path.read_text())
        else:
            report = self.evaluate(row["weights"], row["hidden"], row["layers"], manifest_path,
                                   state["confirmation_games_per_opponent"], request["seed"],
                                   state["threads"], report_path)
        passed = self.promote(row, state, manifest, report, report_path)
        atomic_json(report_path.with_suffix(".decision.json"), {
            "passed": passed, "threshold": state["threshold"], "minimum_score": report["minimum_score"],
            "league_id": manifest["id"], "candidate_sha256": key, "decided_at_utc": now(),
            "confidence": confirmation_confidence(report, state["threshold"])})
        print(json.dumps({"confirmation": row["run_id"], "passed": passed,
                          "minimum": report["minimum_score"], "mean": report["mean_score"],
                          "hero": report["hero_score"], "opponents": len(report["opponents"])}), flush=True)
        return passed

    def promote(self, row, state, manifest, report, report_path):
        if report["league_id"] != manifest["id"] or report["candidate_sha256"] != row["weights_sha256"]:
            raise ValueError("Confirmation does not match this candidate and opponent pool")
        if report["games_per_opponent"] < state["confirmation_games_per_opponent"]:
            raise ValueError("Too few confirmation games")
        expected = [p["paragon_id"] for p in state["paragons"]]
        if [p["paragon_id"] for p in report["opponents"]] != expected:
            raise ValueError("Confirmation must include every archived paragon")
        scores = []
        games = report["games_per_opponent"]
        for archived, match in zip(state["paragons"], report["opponents"]):
            score = (match["wins"] + 0.5 * match["draws"]) / games
            if match["weights_sha256"] != archived["weights_sha256"] or match["invalids"]:
                raise ValueError("Invalid or changed confirmation opponent")
            if match["wins"] + match["draws"] + match["losses"] != games or games % 2:
                raise ValueError("Incomplete confirmation match")
            if sum(match["white"]) != games // 2 or sum(match["black"]) != games // 2:
                raise ValueError("Confirmation colors are unbalanced")
            if not math.isfinite(match["score"]) or abs(score - match["score"]) > 1e-10:
                raise ValueError("Inconsistent confirmation score")
            scores.append(score)
        if abs(report["minimum_score"] - min(scores)) > 1e-10 or abs(report["mean_score"] - sum(scores) / len(scores)) > 1e-10:
            raise ValueError("Confirmation summary does not match the individual opponents")
        confidence = confirmation_confidence(report, state["threshold"])
        if not confidence["passed"]:
            return False
        current = self.load()
        if current["cycle"] != state["cycle"] or current["hero_id"] != state["hero_id"]:
            raise ValueError("Registry changed during confirmation")
        if any(p["weights_sha256"] == row["weights_sha256"] for p in state["paragons"]):
            raise ValueError("This checkpoint is already a paragon")
        paragon = self.freeze(row, len(state["paragons"]), "promoted champion")
        state["paragons"].append(paragon)
        state["promotions"].append({"cycle": state["cycle"], "paragon_id": paragon["paragon_id"],
            "run_id": row["run_id"], "previous_hero_id": state["hero_id"], "minimum_score": min(scores),
            "mean_score": sum(scores) / len(scores), "opponents": len(scores),
            "confirmation": str(Path(report_path).resolve()), "threshold": state["threshold"], "at_utc": now()})
        state["promotions"][-1]["confidence"] = confidence
        state["hero_id"] = paragon["paragon_id"]
        state["cycle"] += 1
        atomic_json(self.registry, state)
        return True

    def arguments(self, state, remaining):
        directory, path, manifest = self.manifest(state)
        hero = next(p for p in state["paragons"] if p["paragon_id"] == state["hero_id"])
        config = configparser.ConfigParser(interpolation=None)
        initial, hidden, layers, legacy = "None", POLICY_HIDDEN, POLICY_LAYERS, False
        if self.initialization == "hero":
            initial = Path(hero["weights"]).with_name("training_format2.bin")
            conversion = convert(hero["weights"], initial, hero["hidden"], hero["layers"])
            atomic_json(initial.with_suffix(".json"), conversion)
            hidden, layers = max(POLICY_HIDDEN, hero["hidden"]), hero["layers"]
            if hidden > hero["hidden"]:
                expanded = initial.with_name(f"training_format2_h{hidden}.bin")
                widen(initial, expanded, hero["hidden"], hero["layers"], hidden)
                initial = expanded
            config.read(hero["config"])
            legacy = hero["observation_size"] == 901
        lr = config.getfloat("train", "learning_rate", fallback=0.003) / (10 if legacy else 1)
        values = {
            "base.observation_size": 899, "base.load_model_path": initial,
            "base.seed": INITIALIZATION_SEED,
            "base.rollout_layout_version": 2,
            "base.log_dir": directory, "base.checkpoint_dir": ROOT / "checkpoints/darkchess_paragons" / directory.name,
            "base.checkpoint_interval": CHECKPOINT_INTERVAL,
            "policy.hidden_size": hidden, "policy.num_layers": layers,
            "vec.total_agents": TOTAL_AGENTS, "train.minibatch_size": MINIBATCH_SIZE,
            "train.horizon": HORIZON,
            "sweep.policy.hidden_size.enabled": 0, "sweep.policy.num_layers.enabled": 0,
            "train.learning_rate": min(0.003, max(0.00003, lr)),
            "sweep.train.learning_rate.min": 0.00003, "sweep.train.learning_rate.max": 0.03,
            "train.gamma": 1, "sweep.train.gamma.enabled": 0,
            "train.gae_lambda": config.getfloat("train", "gae_lambda", fallback=0.95),
            "train.entropy_schedule": "power_law", "train.ent_coef": 0, "train.anneal_ent_coef": 0,
            "train.beta0": config.getfloat("train", "beta0", fallback=0.02) if not legacy else 0.02,
            "train.beta_alpha": config.getfloat("train", "beta_alpha", fallback=0.5) if not legacy else 0.5,
            "train.gpus": 1, "sweep.gpus": self.gpus, "sweep.max_runs": 0,
            "sweep.stop_score": state["threshold"], "sweep.resume_dir": directory / "darkchess",
            "sweep.resume_metric": METRIC, "sweep.max_seconds": max(1, int(remaining)),
            "sweep.stop_file": self.directory / "STOP", "selfplay.enabled": 1,
            "sweep.drain_file": self.drain_file or "None",
            "selfplay.eval_bot_games": 0, "selfplay.eval_games": 0, "selfplay.eval_league_games": 0,
            "selfplay.eval_paragon_games": state["games_per_opponent"],
            "selfplay.eval_paragon_seed": (state["seed"] + state["cycle"] * 1009) % (2**31 - 808),
            "selfplay.eval_paragon_threads": state["threads"], "selfplay.eval_paragon_manifest": path,
            "selfplay.eval_paragon_id": manifest["id"],
            "selfplay.eval_paragon_binary": ROOT / "scripts/evaluate_darkchess_paragons_gpu.py",
            "teacher.enabled": int(self.teacher == "hero"),
            "teacher.model_path": "None", "teacher.weights_sha256": "None",
            "teacher.hidden_size": hero["hidden"], "teacher.num_layers": hero["layers"],
            "train.teacher_coef0": 0.1, "train.teacher_alpha": 0.5,
            "sweep.train.teacher_coef0.enabled": int(self.teacher == "hero"),
            "sweep.train.teacher_alpha.enabled": int(self.teacher == "hero"),
        }
        if self.teacher == "hero":
            teacher_path = Path(hero["weights"]).with_name("training_format2.bin")
            conversion = convert(hero["weights"], teacher_path, hero["hidden"], hero["layers"])
            atomic_json(teacher_path.with_suffix(".json"), conversion)
            values.update({"teacher.model_path": teacher_path, "teacher.weights_sha256": digest(teacher_path)})
        return [f"--{key}={value}" for key, value in values.items()]

    def candidates(self, state):
        directory, _, manifest = self.manifest(state)
        rows = []
        for path in (directory / "darkchess").glob("sweep_*.ini"):
            config = configparser.ConfigParser(interpolation=None)
            config.read(path)
            if not config.has_option("metrics", METRIC):
                continue
            if config["selfplay"]["eval_paragon_id"] != manifest["id"]:
                raise ValueError("Different opponent pools were mixed in one cycle")
            score = config.getfloat("metrics", METRIC)
            if not math.isfinite(score):
                raise ValueError("Nonfinite tuning objective")
            if score >= state["threshold"]:
                row = candidate(path)
                decision = directory / "confirmations" / (row["weights_sha256"] + ".decision.json")
                if not decision.exists():
                    row["minimum_score"] = score
                    rows.append((score, row))
        return [row for _, row in sorted(rows, key=lambda x: x[0], reverse=True)]

    def status(self, state, phase, **extra):
        directory, _, manifest = self.manifest(state)
        hero = next(p for p in state["paragons"] if p["paragon_id"] == state["hero_id"])
        atomic_json(self.directory / "status.json", {
            "status": phase, "checked_at_utc": now(), "cycle": state["cycle"],
            "hero_id": state["hero_id"], "paragons": len(state["paragons"]),
            "league_id": manifest["id"], "threshold": state["threshold"], "retention": "all",
            "metric": METRIC, "cycle_directory": str(directory),
            "job_id": os.environ.get("SLURM_JOB_ID"), "step_id": os.environ.get("SLURM_STEP_ID"),
            "entropy_schedule": state["entropy_schedule"], "gpu_count": self.gpus,
            "parallel_trials": self.gpus, "controller_pid": os.getpid(),
            "search_profile": search_profile(self.initialization, self.teacher),
            "initialization": self.initialization, "initialization_seed": INITIALIZATION_SEED,
            "teacher": self.teacher, "teacher_id": state["hero_id"] if self.teacher == "hero" else None,
            "teacher_loss": "KL(teacher || student) over legal moves" if self.teacher == "hero" else None,
            "teacher_schedule": "teacher_coef0 / (1 + epoch)^teacher_alpha",
            "rollout_layout_version": 2,
            "promotion_gate": "95% simultaneous lower confidence bound on win probability >= threshold",
            "evaluation_backend": "cuda_fp32",
            "fixed_parameters": {"gamma": 1,
                "hidden_size": POLICY_HIDDEN if self.initialization == "random" else max(POLICY_HIDDEN, hero["hidden"]),
                "num_layers": POLICY_LAYERS if self.initialization == "random" else hero["layers"], "total_agents": TOTAL_AGENTS,
                "minibatch_size": MINIBATCH_SIZE, "horizon": HORIZON,
                "checkpoint_interval": CHECKPOINT_INTERVAL},
            "stop_gracefully": "touch " + str(self.directory / "STOP"), **extra})

    def run(self, max_seconds):
        deadline = time.monotonic() + max_seconds
        draining = False
        cancelled = False
        child = None

        def drain(signum, frame):
            nonlocal draining
            draining = True
            if child is not None and child.poll() is None:
                child.send_signal(signal.SIGUSR1)

        def cancel(signum, frame):
            nonlocal draining, cancelled
            draining, cancelled = True, True
            if child is not None and child.poll() is None:
                os.killpg(child.pid, signal.SIGTERM)

        signal.signal(signal.SIGUSR1, drain)
        signal.signal(signal.SIGTERM, cancel)
        signal.signal(signal.SIGINT, cancel)
        while not draining and not self.stop_requested() and time.monotonic() < deadline:
            state = self.load()
            for row in self.candidates(state):
                self.status(state, "confirming", candidate=row["run_id"])
                if self.confirm(row, state):
                    break
                if draining:
                    break
            state = self.load()
            if draining or self.stop_requested() or time.monotonic() >= deadline:
                break
            args = self.arguments(state, deadline - time.monotonic())
            self.status(state, "training")
            print(f'paragons cycle={state["cycle"]} count={len(state["paragons"])} hero={state["hero_id"]} threshold={state["threshold"]} parallel_trials={self.gpus}', flush=True)
            with blocked_sweep_signals():
                if draining:
                    break
                child = subprocess.Popen([str(ROOT / "build" / TRAINER_NAME), "sweep", *args],
                                         cwd=ROOT, start_new_session=True)
            if draining and child.poll() is None:
                child.send_signal(signal.SIGUSR1)
            code = child.wait()
            child = None
            if cancelled:
                self.status(state, "cancelled")
                return 143
            if code:
                self.status(state, "failed", exit_code=code)
                return code if code > 0 else 128 - code
        self.status(self.load(), "stopped" if (self.directory / "STOP").exists() else "allocation_finished")
        return 143 if cancelled else 0


class PairedCycle(Cycle):
    """One archive owner, two independent Protein searches on disjoint GPUs."""
    def __init__(self, *args, **kwargs):
        kwargs["teacher"] = "hero"
        super().__init__(*args, **kwargs)
        if self.gpus < 2 or self.gpus % 2:
            raise ValueError("A paired search needs an even GPU count of at least two")
        self.arms = [Cycle(self.directory, self.archive, self.evaluate,
                           gpus=self.gpus // 2, initialization=self.initialization, teacher=teacher,
                           drain_file=self.drain_file)
                     for teacher in ("hero", "none")]

    def status(self, state, phase, **extra):
        super().status(state, phase, experiment="paired", arms=[{
            "teacher": arm.teacher, "gpu_count": arm.gpus,
            "device_indices": list(range(i * arm.gpus, (i + 1) * arm.gpus)),
            "cycle_directory": str(arm.manifest(state)[0]),
        } for i, arm in enumerate(self.arms)], **extra)

    def run(self, max_seconds):
        deadline = time.monotonic() + max_seconds
        devices = os.environ.get("CUDA_VISIBLE_DEVICES", ",".join(map(str, range(self.gpus)))).split(",")
        if len(devices) < self.gpus:
            raise ValueError("Not enough visible GPUs for both search arms")
        children = {}
        draining = cancelled = False

        def signal_children(signum):
            for child in list(children.values()):
                if child.poll() is None:
                    try:
                        if signum == signal.SIGTERM:
                            os.killpg(child.pid, signum)
                        else:
                            child.send_signal(signum)
                    except ProcessLookupError:
                        pass

        def drain(signum, frame):
            nonlocal draining
            draining = True
            signal_children(signal.SIGUSR1)

        def cancel(signum, frame):
            nonlocal draining, cancelled
            draining = cancelled = True
            signal_children(signal.SIGTERM)

        signal.signal(signal.SIGUSR1, drain)
        signal.signal(signal.SIGTERM, cancel)
        signal.signal(signal.SIGINT, cancel)
        while not draining and not self.stop_requested() and time.monotonic() < deadline:
            state = self.load()
            candidates = [(row["minimum_score"], arm, row)
                          for arm in self.arms for row in arm.candidates(state)]
            for _, arm, row in sorted(candidates, key=lambda item: item[0], reverse=True):
                self.status(state, "confirming", candidate=row["run_id"], candidate_teacher=arm.teacher)
                if arm.confirm(row, state) or draining:
                    break
            state = self.load()
            if draining or self.stop_requested() or time.monotonic() >= deadline:
                break
            children = {}
            self.status(state, "training")
            for i, arm in enumerate(self.arms):
                args = arm.arguments(state, deadline - time.monotonic())
                visible = devices[i * arm.gpus:(i + 1) * arm.gpus]
                print(f'paired teacher={arm.teacher} devices={visible} cycle={state["cycle"]}', flush=True)
                with blocked_sweep_signals():
                    if draining:
                        break
                    children[arm.teacher] = subprocess.Popen(
                        [str(ROOT / "build" / TRAINER_NAME), "sweep", *args], cwd=ROOT,
                        env=dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(visible)), start_new_session=True)
                if draining:
                    signal_children(signal.SIGUSR1)
            finishing = False
            while any(child.poll() is None for child in children.values()):
                if not draining and (self.stop_requested() or time.monotonic() >= deadline):
                    drain(None, None)
                # A threshold or segment boundary in either arm drains both.
                # Archive promotion happens only after all six trials finish.
                if not finishing and any(child.poll() is not None for child in children.values()):
                    signal_children(signal.SIGUSR1)
                    finishing = True
                time.sleep(0.2)
            codes = [child.wait() for child in children.values()]
            children = {}
            if cancelled:
                self.status(state, "cancelled")
                return 143
            failures = [code for code in codes if code]
            if failures:
                self.status(state, "failed", exit_codes=codes)
                return failures[0] if failures[0] > 0 else 128 - failures[0]
        self.status(self.load(), "stopped" if (self.directory / "STOP").exists() else "allocation_finished")
        return 143 if cancelled else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["bootstrap", "verify", "args", "run"])
    parser.add_argument("--state", type=Path, default=STATE)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--old-league", type=Path, default=ROOT / "logs/darkchess_selfplay/league.json")
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--threshold", type=float, default=0.9)
    parser.add_argument("--max-seconds", type=int, default=18000)
    parser.add_argument("--drain-file", type=Path, help="Persistent allocation-specific request to finish active trials")
    parser.add_argument("--gpus", type=int, default=1,
                        help="Concurrent one-GPU Protein trials sharing this cycle's search history")
    parser.add_argument("--initialization", choices=["random", "hero"], default=INITIALIZATION,
                        help="Random weights (default) or the converted/widened archived hero; histories are separate")
    parser.add_argument("--teacher", choices=["hero", "none", "paired"], default=TEACHER,
                        help="Frozen hero, no teacher, or simultaneous equal-size independent searches")
    args = parser.parse_args()
    if args.max_seconds < 1:
        parser.error("--max-seconds must be positive")
    if args.gpus < 1:
        parser.error("--gpus must be positive")
    cls = PairedCycle if args.teacher == "paired" else Cycle
    cycle = cls(args.state, args.archive, gpus=args.gpus, initialization=args.initialization,
                teacher=args.teacher, drain_file=args.drain_file)
    if args.mode == "verify":
        state = cycle.load()
        print(json.dumps({"cycle": state["cycle"], "paragons": len(state["paragons"]), "hero_id": state["hero_id"]}))
        return
    if args.mode == "args":
        print("\n".join(cycle.arguments(cycle.load(), args.max_seconds)))
        return
    with (cycle.directory / "controller.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.mode == "bootstrap":
            state = cycle.bootstrap(args.old_league, args.candidate, args.threshold)
            cycle.status(state, "ready")
            print(json.dumps({"cycle": state["cycle"], "paragons": len(state["paragons"]), "hero_id": state["hero_id"]}))
        else:
            raise SystemExit(cycle.run(args.max_seconds))


if __name__ == "__main__":
    main()
