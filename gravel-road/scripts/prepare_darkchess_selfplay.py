#!/usr/bin/env python3
"""Freeze a neural opponent pool and rescore old checkpoints for a self-play sweep."""
import argparse
import configparser
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / "logs/darkchess_selfplay"
METRIC = "selfplay/league_score"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_trials():
    trials = []
    for path in sorted((ROOT / "logs/darkchess_continuous/darkchess").glob("sweep_*.ini")):
        config = configparser.ConfigParser(interpolation=None)
        config.read(path)
        if not config.has_option("metrics", "selfplay/bot_ladder_perf"):
            continue
        folder = ROOT / config["base"]["checkpoint_dir"] / "darkchess" / config["base"]["run_id"]
        weights = sorted(folder.glob("*.bin"))
        if not weights:
            continue
        trials.append({"run_id": config["base"]["run_id"], "config": str(path), "weights": str(weights[-1]),
                       "hidden": config.getint("policy", "hidden_size"), "layers": config.getint("policy", "num_layers"),
                       "baseline_score": config.getfloat("metrics", "selfplay/bot_ladder_perf")})
    return sorted(trials, key=lambda r: r["baseline_score"], reverse=True)


def prepare(games, seeds):
    STATE.mkdir(parents=True, exist_ok=True)
    record = STATE / "league.json"
    if record.exists():
        return verify()
    trials = read_trials()
    anchors, architectures = [], set()
    for row in trials:
        shape = (row["hidden"], row["layers"])
        if shape in architectures:
            continue
        architectures.add(shape)
        anchors.append(dict(row, weights_sha256=digest(Path(row["weights"]))))
        if len(anchors) == 4:
            break
    if len(anchors) != 4:
        raise ValueError("Need four distinct trained architectures for the initial opponent pool")
    identity = {"format": 1, "coefficient": 0.001, "max_plies": 1000,
                "opponents": [{key: x[key] for key in ("run_id", "hidden", "layers", "weights_sha256")} for x in anchors]}
    league_id = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    directory = ROOT / "leagues/darkchess" / league_id[:16]
    directory.mkdir(parents=True, exist_ok=True)
    manifest = configparser.ConfigParser(interpolation=None)
    manifest["league"] = {"id": league_id, "coefficient": "0.001", "max_plies": "1000"}
    for i, row in enumerate(anchors):
        target = directory / f"opponent_{i}.bin"
        if not target.exists():
            shutil.copyfile(row["weights"], target)
            target.chmod(0o444)
        if digest(target) != row["weights_sha256"]:
            raise ValueError(f"Frozen opponent differs: {target}")
        row["frozen_weights"] = str(target)
        manifest[f"opponent.anchor_{i}"] = {"weights": str(target), "hidden_size": str(row["hidden"]),
            "num_layers": str(row["layers"]), "sha256": row["weights_sha256"]}
    manifest_path = directory / "manifest.ini"
    with manifest_path.open("w") as stream:
        manifest.write(stream)
    manifest_path.chmod(0o444)
    selected = [dict(x) for x in anchors]
    for row in trials:
        if all(row["run_id"] != x["run_id"] for x in selected):
            selected.append(row)
        if len(selected) >= seeds:
            break
    metadata = dict(identity, id=league_id, manifest=str(manifest_path), manifest_sha256=digest(manifest_path),
                    games_per_opponent=games, seed=20261012, threads=4, anchors=anchors,
                    seed_trials=selected, metric=METRIC)
    record.write_text(json.dumps(metadata, indent=2) + "\n")
    return metadata


def verify():
    metadata = json.loads((STATE / "league.json").read_text())
    if digest(Path(metadata["manifest"])) != metadata["manifest_sha256"]:
        raise ValueError("Opponent manifest changed; use a new league ID and rescore the history")
    for row in metadata["anchors"]:
        if digest(Path(row["frozen_weights"])) != row["weights_sha256"]:
            raise ValueError("Frozen opponent weights changed")
    return metadata


def overrides(metadata):
    return {"eval_bot_games": "0", "eval_games": "0", "eval_league_games": str(metadata["games_per_opponent"]),
            "eval_league_seed": str(metadata["seed"]), "eval_league_threads": str(metadata["threads"]),
            "eval_league_manifest": metadata["manifest"], "eval_league_id": metadata["id"],
            "eval_league_binary": "build/evaluate_darkchess_league"}


def rescore(metadata):
    history = STATE / "darkchess"
    reports = STATE / "seed_reports"
    history.mkdir(exist_ok=True)
    reports.mkdir(exist_ok=True)
    for row in metadata["seed_trials"]:
        target = history / (row["run_id"] + ".ini")
        if target.exists():
            continue
        report = reports / (row["run_id"] + ".json")
        started = time.monotonic()
        subprocess.run([str(ROOT / "build/evaluate_darkchess_league"), row["weights"], str(row["hidden"]),
            str(row["layers"]), metadata["manifest"], str(metadata["games_per_opponent"]), str(metadata["seed"]),
            str(metadata["threads"]), str(report)], cwd=ROOT, check=True)
        result = json.loads(report.read_text())
        if result["league_id"] != metadata["id"]:
            raise ValueError("Evaluation returned the wrong league identity")
        config = configparser.ConfigParser(interpolation=None)
        config.read(row["config"])
        config["selfplay"].update(overrides(metadata))
        # Keep original weights and training configuration, replacing only the
        # selection objective with a real neural-match evaluation.
        config["metrics"][METRIC] = str(result["score"])
        config["metrics"]["selfplay/league_games"] = str(metadata["games_per_opponent"] * len(metadata["anchors"]))
        config["metrics"]["selfplay/league_eval_seconds"] = str(time.monotonic() - started)
        for i, opponent in enumerate(result["opponents"]):
            config["metrics"][f"selfplay/league_opponent_{i}_score"] = str(opponent["score"])
        temporary = target.with_suffix(".tmp")
        with temporary.open("w") as stream:
            config.write(stream)
        temporary.replace(target)
        print(json.dumps({"rescored": row["run_id"], "selfplay_score": result["score"],
                          "seconds": round(time.monotonic() - started, 2)}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--games", type=int, default=256)
    parser.add_argument("--seeds", type=int, default=8)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--print-args", action="store_true")
    args = parser.parse_args()
    if args.games < 2 or args.games % 2 or args.seeds < 4:
        parser.error("Need an even positive game count and at least four seed trials")
    if args.verify or args.print_args:
        metadata = verify()
    else:
        metadata = prepare(args.games, args.seeds)
        if not args.prepare_only:
            rescore(metadata)
    if args.print_args:
        for key, value in overrides(metadata).items():
            print(f"--selfplay.{key}={value}")
    else:
        print(json.dumps({"league_id": metadata["id"], "manifest": metadata["manifest"],
                          "opponents": len(metadata["anchors"]), "games_per_opponent": metadata["games_per_opponent"]}), flush=True)


if __name__ == "__main__":
    main()
