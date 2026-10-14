#!/usr/bin/env python3
"""Bounded, paired lambda comparison against a snapshot of the current league."""
import argparse
import configparser
import csv
import fcntl
import itertools
import json
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import time

import darkchess_checkpoint_league as league
from evaluate_darkchess_paragons import atomic_json, digest

ROOT = Path(__file__).resolve().parents[1]
TRAINER = ROOT / "build/puffer_darkchess"
EVALUATOR = ROOT / "build/evaluate_darkchess_gpu"


def training_options(folder, protocol, coefficient, seed):
    options = dict(protocol["training"])
    options.update({
        "base.run_id": f"lambda_{coefficient:g}_seed_{seed}",
        "base.load_model_path": protocol["initial_weights"],
        "base.log_dir": str(folder / "training"),
        "base.checkpoint_dir": str(folder / "checkpoints"),
        "base.seed": seed, "env.seed": seed, "selfplay.seed": seed,
        "selfplay.external_pool": str(folder / "training_pool.ini"),
        "train.reconstruction_lambda": coefficient,
    })
    return options


def prepare(folder, registry, lambdas, seeds, steps, games, seconds):
    if steps <= 0 or steps % (8192 * 64):
        raise ValueError("Training budget must be a positive whole number of rollouts")
    if len(lambdas) != len(set(lambdas)) or 0 not in lambdas or len(lambdas) < 2:
        raise ValueError("Need distinct lambdas including zero and at least one positive value")
    if any(not math.isfinite(x) or x < 0 for x in lambdas):
        raise ValueError("Lambdas must be finite and nonnegative")
    if len(seeds) != len(set(seeds)) or any(not 0 <= x < 2**31 - 808 for x in seeds):
        raise ValueError("Need distinct, valid training seeds")
    if games < 2 or games % 2 or seconds < 60:
        raise ValueError("Need even evaluation games and at least a minute of wall time")
    if (folder / "protocol.json").exists():
        raise ValueError("Experiment already exists; use run to resume its fixed protocol")
    state = json.loads(registry.read_text())
    pool = [next(bot for bot in state["archive"] if bot["id"] == name) for name in state["pool"]]
    if not pool or state["archive"][-1]["id"] != pool[0]["id"]:
        raise ValueError("Expected the newest frozen bot first in the league pool")
    frozen = folder / "inputs"
    frozen.mkdir(parents=True, exist_ok=True)
    opponents = []
    for bot in pool:
        source = Path(bot["weights"])
        if digest(source) != bot["sha256"]:
            raise ValueError("Frozen source changed: " + bot["id"])
        destination = frozen / (bot["id"] + ".bin")
        shutil.copyfile(source, destination)
        destination.chmod(0o444)
        opponents.append({"id": bot["id"], "weights": str(destination),
                          "sha256": digest(destination)})
    league.publish_pool(folder, {"archive": opponents, "pool": [b["id"] for b in opponents]})
    (folder / "training_pool.ini").chmod(0o444)
    pool_id = league.hashlib.sha256(json.dumps(opponents, sort_keys=True).encode()).hexdigest()
    evaluation_opponents = opponents + [{"id": "uniform_random", "weights": "uniform_random",
                                        "sha256": "uniform_random"}]
    for start in range(0, len(evaluation_opponents), 8):
        config = configparser.ConfigParser(interpolation=None)
        config["league"] = {"id": pool_id, "coefficient": "0.001", "max_plies": "10000"}
        for bot in evaluation_opponents[start:start + 8]:
            config["opponent." + bot["id"]] = {"weights": bot["weights"],
                "hidden_size": str(state["hidden"]), "num_layers": str(state["layers"])}
        path = folder / f"evaluation_pool_{start}.ini"
        with path.open("w") as stream:
            config.write(stream)
        path.chmod(0o444)
    training = {
        "base.async": 0, "base.cudagraphs": 1, "base.reset_every_horizon": 0,
        "base.rollout_layout_version": 2, "base.eval_episodes": 0, "base.checkpoint_interval": 0,
        "auxiliary.board_reconstruction": 1, "auxiliary.head_load": "fresh",
        "env.num_agents": 2, "env.num_bots": 0, "env.bot_policy": 1,
        "env.random_opponent_percent": 0.1, "env.max_plies": 10000,
        "vec.total_agents": 8192, "vec.num_buffers": 2, "vec.num_threads": 8,
        "vec.num_policies": 9, "vec.hist_policy_percent": 1, "vec.league_layout": 1,
        "policy.hidden_size": state["hidden"], "policy.num_layers": state["layers"],
        "train.gpus": 1, "train.total_timesteps": steps, "train.horizon": 64,
        "train.minibatch_size": 32768, "train.learning_rate": 0.0003, "train.anneal_lr": 0,
        "train.gamma": 1, "train.gae_lambda": 0.95, "train.entropy_schedule": "power_law",
        "train.beta0": 0.02, "train.beta_alpha": 0.5,
        "selfplay.enabled": 1, "selfplay.opp_timeout_steps": 0,
        "selfplay.checkpoint_callback": "None", "selfplay.eval_bot_games": 0,
        "selfplay.eval_games": 0, "selfplay.eval_league_games": 0,
        "selfplay.eval_paragon_games": 0, "teacher.enabled": 0,
    }
    files = [TRAINER, EVALUATOR, ROOT / "config/default.ini", ROOT / "config/darkchess.ini",
             Path(__file__).resolve(), folder / "training_pool.ini"]
    files += sorted(folder.glob("evaluation_pool_*.ini"))
    protocol = {"format": 1, "created_at": league.now(), "source_registry": str(registry),
        "initial_bot": pool[0]["id"], "initial_weights": opponents[0]["weights"],
        "initial_sha256": opponents[0]["sha256"], "pool_id": pool_id,
        "opponents": evaluation_opponents, "lambdas": lambdas, "seeds": seeds,
        "training": training, "agent_steps_per_trial": steps,
        "learner_steps_per_trial": steps // 2, "games_per_opponent": games,
        "evaluation_seed": 20261014, "confirmation_seed": 20261115,
        "maximum_wall_seconds": seconds, "selection_metric": "mean_neural_win_rate",
        "pinned_files": {str(p): digest(p) for p in files},
        "note": "Exploratory two-seed pilot; fresh optimizer and identical head initialization within each seed. No promotions or opponent changes."}
    atomic_json(folder / "protocol.json", protocol)
    print(json.dumps({"prepared": str(folder), "trials": len(lambdas) * len(seeds),
                      "total_agent_steps": steps * len(lambdas) * len(seeds)}), flush=True)
    return protocol


def verify(protocol):
    for path, sha in protocol["pinned_files"].items():
        if digest(path) != sha:
            raise ValueError("Pinned experiment input changed: " + path)
    for bot in protocol["opponents"]:
        if bot["weights"] != "uniform_random" and digest(bot["weights"]) != bot["sha256"]:
            raise ValueError("Fixed opponent changed: " + bot["id"])


def summarize(report):
    games = report["games_per_opponent"]
    neural = [r for r in report["opponents"] if r["name"] != "uniform_random"]
    return {"mean_neural_win_rate": sum(r["wins"] / games for r in neural) / len(neural),
            "min_neural_win_rate": min(r["wins"] / games for r in neural),
            "random_win_rate": next(r["wins"] / games for r in report["opponents"]
                                    if r["name"] == "uniform_random")}


def comparison(rows, lambdas, seeds):
    controls = {r["seed"]: r for r in rows if r["lambda"] == 0}
    result = []
    for coefficient in lambdas:
        trials = [r for r in rows if r["lambda"] == coefficient]
        if not trials:
            continue
        pairs = [r["mean_neural_win_rate"] - controls[r["seed"]]["mean_neural_win_rate"]
                 for r in trials if r["seed"] in controls]
        entry = {"lambda": coefficient, "completed_seeds": len(trials),
                 "paired_seeds": len(pairs), "expected_seeds": len(seeds)}
        for key in ("mean_neural_win_rate", "min_neural_win_rate", "random_win_rate"):
            entry[key] = sum(r[key] for r in trials) / len(trials)
        entry["paired_delta_pp"] = 100 * sum(pairs) / len(pairs) if pairs else None
        entry["paired_deltas_pp"] = [100 * x for x in pairs]
        entry["mean_reconstruction_ce"] = sum(r["metrics"]["aux/board_reconstruction_loss"] for r in trials) / len(trials)
        result.append(entry)
    return result


def run(folder):
    protocol = json.loads((folder / "protocol.json").read_text())
    verify(protocol)
    begun = time.monotonic()
    deadline = begun + protocol["maximum_wall_seconds"]
    status_path = folder / "status.json"
    result_path = folder / "results.json"
    results = json.loads(result_path.read_text()) if result_path.exists() else {"trials": []}

    def execute(command, output):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Experiment wall-time cap reached")
        with output.open("w") as stream:
            subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT,
                           timeout=remaining, check=True)

    def evaluate(weights, tag, seed):
        rows = []
        for start in range(0, len(protocol["opponents"]), 8):
            output = folder / f"{tag}_batch_{start}.json"
            execute([str(EVALUATOR), str(weights), str(protocol["training"]["policy.hidden_size"]),
                     str(protocol["training"]["policy.num_layers"]),
                     str(folder / f"evaluation_pool_{start}.ini"), str(protocol["games_per_opponent"]),
                     str(seed + start * 101), "8", str(output)], folder / f"{tag}_batch_{start}.out")
            batch = json.loads(output.read_text())
            expected = [b["id"] for b in protocol["opponents"][start:start + 8]]
            if (batch["backend"] != "cuda_fp32" or batch["league_id"] != protocol["pool_id"]
                    or batch["games_per_opponent"] != protocol["games_per_opponent"]
                    or [r["name"] for r in batch["opponents"]] != expected):
                raise ValueError("Evaluation pool, backend, or game count changed")
            league.passes(batch)  # Validates outcomes, invalid moves, and color balance.
            rows.extend(batch["opponents"])
        report = {"weights": str(weights), "sha256": digest(weights),
                  "pool_id": protocol["pool_id"], "games_per_opponent": protocol["games_per_opponent"],
                  "seed": seed, "opponents": rows}
        atomic_json(folder / (tag + ".json"), report)
        return summarize(report)

    def publish():
        results["comparison"] = comparison(results["trials"], protocol["lambdas"], protocol["seeds"])
        results["elapsed_this_run_seconds"] = time.monotonic() - begun
        atomic_json(result_path, results)
        with (folder / "comparison.csv").open("w", newline="") as stream:
            columns = ["lambda", "completed_seeds", "paired_seeds", "mean_neural_win_rate",
                       "min_neural_win_rate", "random_win_rate", "paired_delta_pp", "mean_reconstruction_ce"]
            writer = csv.DictWriter(stream, columns, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(results["comparison"])

    try:
        if "initial" not in results:
            atomic_json(status_path, {"state": "evaluating_start", "at": league.now(), "pid": os.getpid()})
            results["initial"] = evaluate(protocol["initial_weights"], "initial", protocol["evaluation_seed"])
            publish()
        order = list(itertools.product(protocol["seeds"], protocol["lambdas"]))
        random.Random(73).shuffle(order)
        for seed, coefficient in order:
            if any(r["seed"] == seed and r["lambda"] == coefficient for r in results["trials"]):
                continue
            verify(protocol)
            options = training_options(folder, protocol, coefficient, seed)
            run_id = options["base.run_id"]
            command = [str(TRAINER), "train"] + [f"--{k}={v}" for k, v in options.items()]
            atomic_json(folder / (run_id + "_command.json"), command)
            atomic_json(status_path, {"state": "training", "at": league.now(), "pid": os.getpid(),
                "lambda": coefficient, "seed": seed, "completed": len(results["trials"]),
                "total_trials": len(order), "log": str(folder / (run_id + ".out"))})
            print(json.dumps({"event": "training", "lambda": coefficient, "seed": seed}), flush=True)
            started = time.monotonic()
            execute(command, folder / (run_id + ".out"))
            config = configparser.ConfigParser(interpolation=None)
            config.read(folder / "training/darkchess" / (run_id + ".ini"))
            metrics = {k: float(v) for k, v in config["metrics"].items()}
            if metrics["agent_steps"] != protocol["agent_steps_per_trial"]:
                raise ValueError("Unequal training budget")
            weights = folder / "checkpoints/darkchess" / run_id / f'{protocol["agent_steps_per_trial"]:016d}.bin'
            head = Path(str(weights) + ".recon")
            if not head.exists() or digest(protocol["initial_weights"]) != protocol["initial_sha256"]:
                raise ValueError("Missing auxiliary checkpoint or changed starting policy")
            trained = time.monotonic() - started
            scores = evaluate(weights, run_id + "_evaluation", protocol["evaluation_seed"])
            row = {"lambda": coefficient, "seed": seed, "weights": str(weights),
                   "sha256": digest(weights), "head_sha256": digest(head), "metrics": metrics,
                   "training_seconds": trained, **scores}
            results["trials"].append(row)
            publish()
            print(json.dumps({"event": "completed", **{k: row[k] for k in
                  ("lambda", "seed", "mean_neural_win_rate", "min_neural_win_rate", "random_win_rate", "training_seconds")}}), flush=True)
        # Fresh evaluation seeds for the selected positive lambda and its paired
        # controls; no extra training and no pool changes after selection.
        best = max((r for r in results["comparison"] if r["lambda"] > 0),
                   key=lambda r: r["mean_neural_win_rate"])["lambda"]
        results.setdefault("confirmation", [])
        for row in results["trials"]:
            if row["lambda"] not in (0, best) or any(r["seed"] == row["seed"]
                    and r["lambda"] == row["lambda"] for r in results["confirmation"]):
                continue
            scores = evaluate(row["weights"], f'confirm_lambda_{row["lambda"]:g}_seed_{row["seed"]}',
                              protocol["confirmation_seed"])
            results["confirmation"].append(dict(row, **scores))
            publish()
        verify(protocol)
        results["selected_positive_lambda"] = best
        results["confirmation_comparison"] = comparison(results["confirmation"], [0, best], protocol["seeds"])
        publish()
        atomic_json(status_path, {"state": "complete", "at": league.now(), "completed": len(order),
            "selected_positive_lambda": best, "elapsed_seconds": time.monotonic() - begun})
    except Exception as error:
        publish()
        atomic_json(status_path, {"state": "stopped", "at": league.now(), "error": str(error),
                                 "completed": len(results["trials"])})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "run"])
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--registry", type=Path)
    parser.add_argument("--lambdas", type=float, nargs="+", default=[0, 0.01, 0.1, 1])
    parser.add_argument("--seeds", type=int, nargs="+", default=[73, 137])
    parser.add_argument("--steps", type=int, default=25165824)
    parser.add_argument("--games", type=int, default=512)
    parser.add_argument("--max-minutes", type=float, default=45)
    args = parser.parse_args()
    folder = args.folder.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "experiment.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.command == "prepare":
            if not args.registry:
                parser.error("prepare needs --registry")
            prepare(folder, args.registry.resolve(), args.lambdas, args.seeds,
                    args.steps, args.games, args.max_minutes * 60)
        else:
            run(folder)


if __name__ == "__main__":
    main()
