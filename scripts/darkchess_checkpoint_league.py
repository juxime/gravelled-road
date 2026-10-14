#!/usr/bin/env python3
"""Continue one learner, freezing 90%-win snapshots into a recent/older league."""
import argparse
import configparser
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys

from evaluate_darkchess_paragons import atomic_json, digest

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_STATE = ROOT / "logs/darkchess_checkpoint_league"
TRAINER = ROOT / "build/puffer_darkchess"
EVALUATOR = ROOT / "build/evaluate_darkchess_gpu"


def now():
    return datetime.now(timezone.utc).isoformat()


def select_pool(archive, seed):
    """All four newest, newest first, plus four distinct uniform older draws."""
    recent = list(reversed(archive[-4:]))
    older = archive[:-4]
    return recent + random.Random(seed).sample(older, min(4, len(older)))


def training_slots(pool):
    if not pool:
        raise ValueError("Cannot train against an empty frozen pool")
    others = pool[1:] or pool
    return [pool[0]] + [others[i % len(others)] for i in range(7)]


def passes(report, threshold=0.9):
    games = report["games_per_opponent"]
    if games < 2 or games % 2 or not report["opponents"]:
        raise ValueError("Incomplete promotion evaluation")
    for row in report["opponents"]:
        if (row["wins"] + row["draws"] + row["losses"] != games
                or row["invalids"] != 0 or any(row[k] < 0 for k in ("wins", "draws", "losses"))
                or sum(row["white"]) != games // 2 or sum(row["black"]) != games // 2
                or [a + b for a, b in zip(row["white"], row["black"])]
                != [row["wins"], row["draws"], row["losses"]]):
            raise ValueError("Invalid or unbalanced evaluation")
    # Draws are not wins. Every selected opponent must pass individually.
    return all(row["wins"] / games >= threshold for row in report["opponents"])


@contextmanager
def locked(folder, name="registry.lock"):
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / name).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | (fcntl.LOCK_NB if name == "run.lock" else 0))
        yield


def load(folder):
    state = json.loads((folder / "registry.json").read_text())
    archive = state["archive"]
    ids = [p["id"] for p in archive]
    if len(ids) != len(set(ids)) or len(state["pool"]) != len(set(state["pool"])):
        raise ValueError("Duplicate frozen bots")
    if state["pool"] != [p["id"] for p in select_pool(archive, state["pool_seed"])]:
        raise ValueError("Pool no longer matches its recorded sampling seed")
    for bot in archive:
        if digest(bot["weights"]) != bot["sha256"]:
            raise ValueError("Frozen bot changed: " + bot["id"])
    return state


def save(folder, state):
    state["updated_at"] = now()
    atomic_json(folder / "registry.json", state)


def publish_pool(folder, state):
    by_id = {p["id"]: p for p in state["archive"]}
    pool = [by_id[i] for i in state["pool"]]
    config = configparser.ConfigParser(interpolation=None)
    for i, bot in enumerate(training_slots(pool)):
        config[f"opponent.slot{i}"] = {"weights": bot["weights"], "bot_id": bot["id"]}
    path = folder / "training_pool.ini"
    temporary = path.with_suffix(".tmp")
    with temporary.open("w") as stream:
        config.write(stream)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def evaluate(folder, state, weights, opponents, games, seed, tag):
    directory = folder / "evaluations" / tag
    directory.mkdir(parents=True, exist_ok=True)
    identities = [(p["id"], p.get("sha256", "uniform_random")) for p in opponents]
    pool_id = hashlib.sha256(json.dumps(identities, sort_keys=True).encode()).hexdigest()
    rows = []
    # Eight neural bots plus the permanent random baseline require two batches.
    for start in range(0, len(opponents), 8):
        group = opponents[start:start + 8]
        config = configparser.ConfigParser(interpolation=None)
        config["league"] = {"id": pool_id, "coefficient": "0.001", "max_plies": "10000"}
        for bot in group:
            config["opponent." + bot["id"]] = {
                "weights": bot.get("weights", "uniform_random"),
                "hidden_size": str(state["hidden"]), "num_layers": str(state["layers"])}
        manifest = directory / f"batch-{start}.ini"
        with manifest.open("w") as stream:
            config.write(stream)
        output = directory / f"batch-{start}.json"
        subprocess.run([str(EVALUATOR), str(weights), str(state["hidden"]), str(state["layers"]),
                        str(manifest), str(games), str(seed + start * 101), "8", str(output)],
                       check=True, cwd=ROOT)
        batch = json.loads(output.read_text())
        if (batch["backend"] != "cuda_fp32" or batch["league_id"] != pool_id
                or batch["games_per_opponent"] != games
                or [r["name"] for r in batch["opponents"]] != [b["id"] for b in group]):
            raise ValueError("Evaluation returned a different opponent pool")
        rows.extend(batch["opponents"])
    report = {"weights": str(weights), "sha256": digest(weights), "pool_id": pool_id,
              "at": now(), "total_steps": state["total_steps"], "pool": list(state["pool"]),
              "seed": seed, "games_per_opponent": games, "opponents": rows}
    passes(report)  # Validate counts even when the candidate fails the threshold.
    atomic_json(directory / "report.json", report)
    return report


def freeze(folder, state, weights, report, confirmation):
    sha = digest(weights)
    if sha != report["sha256"] or sha != confirmation["sha256"]:
        raise ValueError("Candidate changed during qualification")
    if (report["pool_id"] != confirmation["pool_id"] or report["seed"] == confirmation["seed"]
            or not passes(report, state["threshold"]) or not passes(confirmation, state["threshold"])):
        raise ValueError("Promotion needs independent passing evaluations of the same pool")
    if any(bot["sha256"] == sha for bot in state["archive"]):
        raise ValueError("Candidate is already frozen")
    bot_id = f"b{len(state['archive']):04d}"
    destination = folder / "archive" / (bot_id + ".bin")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if digest(destination) != sha:
            raise ValueError("Refusing to overwrite a different frozen bot")
    else:
        temporary = destination.with_suffix(".tmp")
        shutil.copyfile(weights, temporary)
        with temporary.open("rb") as stream:
            os.fsync(stream.fileno())
        temporary.chmod(0o444)
        temporary.replace(destination)
    head = Path(str(weights) + ".recon")
    if head.exists():
        frozen_head = Path(str(destination) + ".recon")
        if frozen_head.exists() and digest(frozen_head) != digest(head):
            raise ValueError("Frozen reconstruction head changed")
        if not frozen_head.exists():
            temporary = Path(str(frozen_head) + ".tmp")
            shutil.copyfile(head, temporary)
            temporary.chmod(0o444)
            temporary.replace(frozen_head)
    bot = {"id": bot_id, "weights": str(destination), "sha256": sha, "created_at": now(),
           "source": str(weights), "total_steps": state["total_steps"],
           "qualification": report, "confirmation": confirmation}
    state["archive"].append(bot)
    state["pool_seed"] = state["seed"] + len(state["archive"]) * 1009
    state["pool"] = [p["id"] for p in select_pool(state["archive"], state["pool_seed"])]
    print(json.dumps({"event": "promoted", "bot": bot_id, "pool": state["pool"],
                      "minimum_win_rate": min(r["wins"] / confirmation["games_per_opponent"]
                                              for r in confirmation["opponents"])}), flush=True)


def check_candidate(folder, state, weights):
    state["checks"] += 1
    seed = (state["seed"] + state["checks"] * 10007) % 2000000000
    save(folder, state)  # A killed evaluation never reuses its seed on resume.
    opponents = [{"id": "uniform_random"}] + [p for bot_id in state["pool"]
                                                for p in state["archive"] if p["id"] == bot_id]
    tag = f"check-{state['checks']:06d}"
    report = evaluate(folder, state, weights, opponents, state["probe_games"], seed, tag + "-probe")
    rates = {r["name"]: r["wins"] / report["games_per_opponent"] for r in report["opponents"]}
    state["last_evaluation"] = {"path": str(folder / "evaluations" / (tag + "-probe") / "report.json"),
                                "win_rates": rates, "at": now()}
    print(json.dumps({"event": "evaluation", "check": state["checks"], "win_rates": rates}), flush=True)
    if passes(report, state["threshold"]):
        confirmation = evaluate(folder, state, weights, opponents, state["confirmation_games"],
                                seed + 1000003, tag + "-confirmation")
        if passes(confirmation, state["threshold"]):
            freeze(folder, state, weights, report, confirmation)
    save(folder, state)
    if state["archive"]:
        publish_pool(folder, state)


def checkpoint(args):
    folder = args.state.resolve()
    with locked(folder):
        state = load(folder)
        state["latest_weights"] = str(args.weights.resolve())
        state["total_steps"] = state["run_base_steps"] + args.step
        save(folder, state)
        if (folder / "STOP").exists():
            return 3
        check_candidate(folder, state, args.weights.resolve())
        # Keep every promoted bot; bound storage for ordinary learner snapshots.
        snapshots = sorted((folder / "checkpoints").glob("darkchess/*/*.bin"),
                           key=lambda p: p.stat().st_mtime_ns, reverse=True)
        for old in snapshots[2:]:
            if old.resolve() != args.weights.resolve():
                head = Path(str(old) + ".recon")
                if head.exists():
                    head.unlink()
                old.unlink()
    return 0


def train_command(folder, state, steps):
    run_id = f"league_{state['runs']:06d}"
    options = {
        "base.run_id": run_id, "base.load_model_path": state["latest_weights"],
        "base.log_dir": folder / "training", "base.checkpoint_dir": folder / "checkpoints",
        "base.async": 0, "base.eval_episodes": 0, "base.checkpoint_interval": 12,
        "env.num_agents": 2 if state["archive"] else 1,
        "env.num_bots": 0 if state["archive"] else 1, "env.bot_policy": 1,
        "env.random_opponent_percent": 0.1 if state["archive"] else 0,
        "env.max_plies": 10000, "env.seed": state["seed"],
        "vec.total_agents": 8192, "vec.num_buffers": 2, "vec.num_threads": 8,
        "vec.num_policies": 9 if state["archive"] else 1,
        "vec.hist_policy_percent": 1 if state["archive"] else 0,
        "vec.league_layout": int(bool(state["archive"])),
        "policy.hidden_size": state["hidden"], "policy.num_layers": state["layers"],
        "train.gpus": 1, "train.total_timesteps": steps, "train.horizon": 64,
        "auxiliary.board_reconstruction": state.get("reconstruction_enabled", 0),
        "train.reconstruction_lambda": state.get("reconstruction_lambda", 0),
        "train.minibatch_size": 32768, "train.learning_rate": 0.0003,
        "train.anneal_lr": 0, "train.gamma": 1, "train.gae_lambda": 0.95,
        "train.entropy_schedule": "power_law", "train.beta0": 0.02, "train.beta_alpha": 0.5,
        "selfplay.enabled": int(bool(state["archive"])), "selfplay.opp_timeout_steps": 0,
        "selfplay.eval_bot_games": 0, "selfplay.external_pool": folder / "training_pool.ini",
        "selfplay.checkpoint_callback": Path(__file__).resolve(),
        "selfplay.checkpoint_callback_state": folder, "teacher.enabled": 0}
    return [str(TRAINER), "train"] + [f"--{k}={v}" for k, v in options.items()]


def run(args):
    folder = args.state.resolve()
    with locked(folder, "run.lock"):
        with locked(folder):
            if not (folder / "registry.json").exists():
                if not args.initial_weights:
                    raise ValueError("First launch requires --initial-weights")
                state = {"format": 1, "seed": 73, "hidden": 512, "layers": 4, "threshold": 0.9,
                         "probe_games": 256, "confirmation_games": 1024, "archive": [], "pool": [],
                         "pool_seed": 73, "checks": 0, "runs": 0,
                         "total_steps": args.initial_steps, "run_base_steps": args.initial_steps,
                         "latest_weights": str(args.initial_weights.resolve()),
                         "reconstruction_enabled": int(args.reconstruction_lambda is not None),
                         "reconstruction_lambda": args.reconstruction_lambda or 0}
                save(folder, state)
            state = load(folder)
            if args.reconstruction_lambda is not None and (
                    not state.get("reconstruction_enabled", 0)
                    or state.get("reconstruction_lambda") != args.reconstruction_lambda):
                raise ValueError("Use a separate league state for a different reconstruction lambda")
            if (folder / "STOP").exists():
                return 0
            if not state["archive"]:
                check_candidate(folder, state, Path(state["latest_weights"]))
            if state["archive"]:
                publish_pool(folder, state)
        while not (folder / "STOP").exists():
            with locked(folder):
                state = load(folder)
                state["runs"] += 1
                state["run_base_steps"] = state["total_steps"]
                save(folder, state)
                # Initial random-only recovery chunks end before changing layout.
                steps = args.steps if state["archive"] else 12582912
                command = train_command(folder, state, steps)
                log = folder / f"trainer-{state['runs']:06d}.out"
                atomic_json(folder / "active.json", {"at": now(), "log": str(log), "command": command,
                            "job": os.environ.get("SLURM_JOB_ID"), "step": os.environ.get("SLURM_STEP_ID"),
                            "pool": state["pool"]})
            with log.open("a") as stream:
                process = subprocess.Popen(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
                print(json.dumps({"event": "training", "pid": process.pid, "log": str(log),
                                  "pool": state["pool"]}), flush=True)
                if process.wait() != 0:
                    raise RuntimeError("Trainer failed; inspect " + str(log))
            if args.once:
                break
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["run", "checkpoint"])
    parser.add_argument("--state", type=Path, default=DEFAULT_STATE)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--step", type=int, default=0)
    parser.add_argument("--initial-weights", type=Path)
    parser.add_argument("--initial-steps", type=int, default=99614720)
    parser.add_argument("--steps", type=int, default=1000000000000)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--reconstruction-lambda", type=float,
                        help="Enable reconstruction (including a lambda=0 control); use separate --state directories")
    args = parser.parse_args()
    if args.steps < 524288 or args.step < 0 or args.initial_steps < 0:
        parser.error("Invalid training step count")
    if args.reconstruction_lambda is not None and not 0 <= args.reconstruction_lambda < float("inf"):
        parser.error("Reconstruction lambda must be finite and nonnegative")
    if args.command == "checkpoint" and args.weights is None:
        parser.error("checkpoint requires --weights")
    return checkpoint(args) if args.command == "checkpoint" else run(args)


if __name__ == "__main__":
    sys.exit(main())
