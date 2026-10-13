#!/usr/bin/python3
"""Short parallel GPU trials verify warm start, beta decay, evaluation and draining."""
import argparse
import configparser
import json
import math
import os
from pathlib import Path
import subprocess
import time

from darkchess_paragons import (Cycle, ROOT, SEARCH_PROFILE, TRAINER_NAME, CUDA_TEST_NAME,
                               POLICY_HIDDEN, TOTAL_AGENTS, MINIBATCH_SIZE, HORIZON)
from evaluate_darkchess_paragons import atomic_json, digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", type=int, default=1)
    parser.add_argument("--report", type=Path, default=ROOT / "logs/darkchess_paragons/qualification.json")
    args = parser.parse_args()
    if args.gpus < 1:
        parser.error("--gpus must be positive")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    devices = visible.split(",") if visible is not None else [str(i) for i in range(args.gpus)]
    if len(devices) < args.gpus:
        raise ValueError("Fewer visible CUDA devices than requested qualification trials")
    for device in devices[:args.gpus]:
        subprocess.run([str(ROOT / "build" / CUDA_TEST_NAME)], check=True,
                       env=dict(os.environ, CUDA_VISIBLE_DEVICES=device))
    cycle = Cycle(gpus=args.gpus)
    state = cycle.load()
    tag = f'{os.environ.get("SLURM_JOB_ID", "local")}_{os.environ.get("SLURM_STEP_ID", "batch")}_{time.time_ns()}'
    logs = ROOT / "logs/paragon_qualification" / tag
    weights = ROOT / "checkpoints/paragon_qualification" / tag
    (logs / "darkchess").mkdir(parents=True)
    sweep_args = cycle.arguments(state, 180)
    steps = TOTAL_AGENTS * HORIZON * 3
    overrides = {
        "base.log_dir": logs, "base.checkpoint_dir": weights,
        "sweep.resume_dir": logs / "darkchess", "sweep.stop_score": 0,
        "train.total_timesteps": steps, "sweep.train.total_timesteps.min": steps,
        "sweep.train.total_timesteps.max": 2 * steps,
        "train.beta0": 0.08, "train.beta_alpha": 0.5,
        "selfplay.eval_paragon_games": 16,
    }
    subprocess.run([str(ROOT / "build" / TRAINER_NAME), "sweep", *sweep_args,
                    *(f"--{key}={value}" for key, value in overrides.items())], cwd=ROOT, check=True)
    configs = list((logs / "darkchess").glob("sweep_*.ini"))
    if len(configs) != args.gpus:
        raise ValueError("Reaching the target must drain exactly the initial parallel trials")
    trials = []
    for path in sorted(configs):
        config = configparser.ConfigParser(interpolation=None)
        config.read(path)
        if config.getint("train", "gpus") != 1:
            raise ValueError("Each independent trial must use one GPU")
        if config.getfloat("train", "gamma") != 1 or config.getint("sweep.train.gamma", "enabled") != 0:
            raise ValueError("Discount must remain fixed at one in every trial")
        if (config.getint("vec", "total_agents") != TOTAL_AGENTS
                or config.getint("train", "minibatch_size") != MINIBATCH_SIZE
                or config.getint("train", "horizon") != HORIZON
                or config.getint("policy", "hidden_size") < POLICY_HIDDEN):
            raise ValueError("Qualification must exercise the full production training shape")
        run = weights / "darkchess" / config["base"]["run_id"]
        initial = run / "0000000000000000.bin"
        if digest(initial) != digest(config["base"]["load_model_path"]):
            raise ValueError("The trainable policy did not start from the hero's exact converted weights")
        epochs = config.getint("metrics", "epoch")
        beta = config.getfloat("metrics", "train/entropy_beta")
        expected_beta = config.getfloat("train", "beta0") / epochs**config.getfloat("train", "beta_alpha")
        if not math.isclose(beta, expected_beta, rel_tol=1e-6):
            raise ValueError("Logged entropy coefficient does not follow the requested power law")
        report = json.loads((run / "paragon_eval.json").read_text())
        if report.get("backend") != "cuda_fp32" or report.get("gpu_offset") != config.getint("base", "gpu_offset"):
            raise ValueError("Training and paragon evaluation must use the same assigned GPU")
        if len(report["opponents"]) != len(state["paragons"]) or report["total_games"] != 16 * len(state["paragons"]):
            raise ValueError("The qualification did not evaluate every paragon")
        if not math.isclose(config.getfloat("metrics", "selfplay/paragon_min_score"), report["minimum_score"], abs_tol=1e-7):
            raise ValueError("The tuner did not receive the worst opponent score")
        trials.append({"config": str(path), "gpu_offset": config.getint("base", "gpu_offset"),
                       "evaluation_backend": report["backend"], "evaluation_gpu_offset": report["gpu_offset"],
                       "epochs": epochs, "final_beta": beta, "games": report["total_games"],
                       "warm_start_sha256": digest(initial)})
    if {trial["gpu_offset"] for trial in trials} != set(range(args.gpus)):
        raise ValueError("Parallel trials did not use disjoint GPUs")
    result = {"passed": True, "gpu_count": args.gpus, "trials": trials, "evaluation_backend": "cuda_fp32",
              "search_profile": SEARCH_PROFILE, "fixed_parameters": {"gamma": 1,
                  "total_agents": TOTAL_AGENTS, "minibatch_size": MINIBATCH_SIZE, "horizon": HORIZON},
              "games": sum(trial["games"] for trial in trials), "paragons": len(state["paragons"]),
              "threshold_stopped_after_trials": len(trials), "checked_at_utc": time.time(),
              "job_id": os.environ.get("SLURM_JOB_ID"), "step_id": os.environ.get("SLURM_STEP_ID")}
    atomic_json(args.report, result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
