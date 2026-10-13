#!/usr/bin/python3
"""One short GPU trial verifies warm start, beta decay, evaluation and stopping."""
import configparser
import json
import math
import os
from pathlib import Path
import subprocess
import time

from darkchess_paragons import Cycle, ROOT
from evaluate_darkchess_paragons import atomic_json, digest


def main():
    subprocess.run([str(ROOT / "build/test_darkchess_paragons_cuda")], check=True)
    cycle = Cycle()
    state = cycle.load()
    tag = f'{os.environ.get("SLURM_JOB_ID", "local")}_{os.environ.get("SLURM_STEP_ID", "batch")}_{time.time_ns()}'
    logs = ROOT / "logs/paragon_qualification" / tag
    weights = ROOT / "checkpoints/paragon_qualification" / tag
    (logs / "darkchess").mkdir(parents=True)
    args = cycle.arguments(state, 180)
    overrides = {
        "base.log_dir": logs, "base.checkpoint_dir": weights,
        "sweep.resume_dir": logs / "darkchess", "sweep.stop_score": 0,
        "train.total_timesteps": 131072, "sweep.train.total_timesteps.min": 131072,
        "sweep.train.total_timesteps.max": 262144, "vec.total_agents": 128,
        "train.minibatch_size": 1024, "train.beta0": 0.08, "train.beta_alpha": 0.5,
        "selfplay.eval_paragon_games": 16,
    }
    subprocess.run([str(ROOT / "build/puffer_darkchess_paragons"), "sweep", *args,
                    *(f"--{key}={value}" for key, value in overrides.items())], cwd=ROOT, check=True)
    configs = list((logs / "darkchess").glob("sweep_*.ini"))
    if len(configs) != 1:
        raise ValueError("The target score must stop the unlimited sweep after one qualification trial")
    config = configparser.ConfigParser(interpolation=None)
    config.read(configs[0])
    run = weights / "darkchess" / config["base"]["run_id"]
    initial = run / "0000000000000000.bin"
    if digest(initial) != digest(config["base"]["load_model_path"]):
        raise ValueError("The trainable policy did not start from the hero's exact converted weights")
    epochs = config.getint("metrics", "epoch")
    beta = config.getfloat("metrics", "train/entropy_beta")
    if not math.isclose(beta, 0.08 / (1 + epochs - 1)**0.5, rel_tol=1e-6):
        raise ValueError("Logged entropy coefficient does not follow the requested power law")
    report = json.loads((run / "paragon_eval.json").read_text())
    if len(report["opponents"]) != len(state["paragons"]) or report["total_games"] != 16 * len(state["paragons"]):
        raise ValueError("The qualification did not evaluate every paragon")
    if not math.isclose(config.getfloat("metrics", "selfplay/paragon_min_score"), report["minimum_score"], abs_tol=1e-7):
        raise ValueError("The tuner did not receive the worst opponent score")
    result = {"passed": True, "config": str(configs[0]), "epochs": epochs, "final_beta": beta,
              "games": report["total_games"], "paragons": len(state["paragons"]),
              "warm_start_sha256": digest(initial), "threshold_stopped_after_trials": 1}
    atomic_json(ROOT / "logs/darkchess_paragons/qualification.json", result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
