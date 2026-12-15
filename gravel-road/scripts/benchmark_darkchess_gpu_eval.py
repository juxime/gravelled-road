#!/usr/bin/python3
"""Compare complete CPU and CUDA paragon matches for one completed trial."""
import argparse
import configparser
import json
from pathlib import Path
import time

from evaluate_darkchess_paragons import evaluate, atomic_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="Completed trial's INI file")
    parser.add_argument("--report", type=Path, default=Path("reports/darkchess_gpu_evaluation.json"))
    parser.add_argument("--games", type=int, default=256)
    parser.add_argument("--gpu-offset", type=int, default=0)
    args = parser.parse_args()
    config = configparser.ConfigParser(interpolation=None)
    config.read(args.config)
    run = Path(config["base"]["checkpoint_dir"]) / "darkchess" / config["base"]["run_id"]
    previous = json.loads((run / "paragon_eval.json").read_text())
    manifest = Path(config["selfplay"]["eval_paragon_manifest"])
    directory = args.report.parent / (args.report.stem + "_matches")
    directory.mkdir(parents=True, exist_ok=True)
    report = {"candidate": previous["candidate_weights"], "config": str(args.config.resolve()),
              "manifest": str(manifest), "cases": []}
    for backend in ("cpu", "cuda"):
        started = time.perf_counter()
        result = evaluate(previous["candidate_weights"], previous["hidden"], previous["layers"],
                          manifest, args.games, previous["seed"], 4, directory / f"{backend}.json",
                          backend=backend, gpu_offset=args.gpu_offset)
        row = {"backend": backend, "wall_seconds": time.perf_counter() - started,
               "minimum": result["minimum_score"], "mean": result["mean_score"], "games": result["total_games"],
               "opponents": [{key: opponent[key] for key in ("paragon_id", "wins", "draws", "losses", "score")}
                             for opponent in result["opponents"]]}
        report["cases"].append(row)
        print(json.dumps(row), flush=True)
    cpu, gpu = report["cases"]
    report["speedup"] = cpu["wall_seconds"] / gpu["wall_seconds"]
    report["max_score_difference"] = max(abs(a["score"] - b["score"])
        for a, b in zip(cpu["opponents"], gpu["opponents"]))
    atomic_json(args.report, report)
    if report["max_score_difference"] > 1 / args.games:
        raise ValueError("CPU/GPU match scores differ by more than one game per opponent")


if __name__ == "__main__":
    main()
