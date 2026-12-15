#!/usr/bin/python3
"""Short parallel GPU trials verify initialization, beta decay, evaluation and draining."""
import argparse
from array import array
import configparser
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import subprocess
import time

from darkchess_paragons import (Cycle, ROOT, TRAINER_NAME, CUDA_TEST_NAME, search_profile,
                               POLICY_HIDDEN, POLICY_LAYERS, TOTAL_AGENTS, MINIBATCH_SIZE, HORIZON,
                               INITIALIZATION, INITIALIZATION_SEED, TEACHER)
from evaluate_darkchess_paragons import atomic_json, digest


def validate_initialization(config, initial, initialization):
    load = config["base"]["load_model_path"]
    initial_hash = digest(initial)
    if initialization == "hero":
        if load == "None" or initial_hash != digest(load):
            raise ValueError("The policy did not start from the hero's exact converted weights")
    else:
        if load != "None" or config.getint("base", "seed") != INITIALIZATION_SEED:
            raise ValueError("Random initialization must not load a checkpoint and must use the fixed seed")
        hidden = config.getint("policy", "hidden_size")
        layers = config.getint("policy", "num_layers")
        values = array("f"); values.frombytes(Path(initial).read_bytes())
        expected = hidden * (899 + 4674) + layers * 3 * hidden * hidden
        if len(values) != expected or not all(math.isfinite(v) for v in values):
            raise ValueError("Invalid random initialization checkpoint")
        decoder = values[hidden * 899:hidden * (899 + 4674)]
        if not any(decoder):
            raise ValueError("Random decoder cannot be entirely zero")
        # Widened P4 starts with extra decoder columns zero; random init does not.
        if hidden > 64 and not any(decoder[row * hidden + col]
                for row in range(4674) for col in range(64, hidden)):
            raise ValueError("Random policy must initialize the full-width decoder")
    return initial_hash


def optimizer_updates_per_rollout(config):
    # Half the boards face history; each such board still has one learner.
    # The other boards have two learners. With the production settings this
    # leaves 6,144 learner rows, not 4,096, and twelve minibatches per rollout.
    agents = config.getint("vec", "total_agents")
    buffers = config.getint("vec", "num_buffers")
    if config.getint("env", "num_agents") != 2 or agents % (2 * buffers):
        raise ValueError("Expected equally divided two-player Darkchess boards")
    historical = 0
    if config.getint("vec", "num_policies") > 1:
        historical = buffers * int(config.getfloat("vec", "hist_policy_percent") * (agents // (2 * buffers)))
    return int(config.getfloat("train", "replay_ratio") * (agents - historical)
               * config.getint("train", "horizon") / config.getint("train", "minibatch_size"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", type=int, default=1)
    parser.add_argument("--report", type=Path, default=ROOT / "logs/darkchess_paragons/qualification.json")
    parser.add_argument("--initialization", choices=["random", "hero"], default=INITIALIZATION)
    parser.add_argument("--teacher", choices=["hero", "none", "paired"], default=TEACHER)
    args = parser.parse_args()
    if args.gpus < 1:
        parser.error("--gpus must be positive")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    devices = visible.split(",") if visible is not None else [str(i) for i in range(args.gpus)]
    if len(devices) < args.gpus:
        raise ValueError("Fewer visible CUDA devices than requested qualification trials")
    if args.teacher == "paired":
        if args.gpus < 2 or args.gpus % 2:
            parser.error("Paired qualification requires an even number of GPUs")
        count = args.gpus // 2
        def qualify_arm(index, teacher):
            report = args.report.with_name(args.report.stem + f".{teacher}.json")
            subset = devices[index * count:(index + 1) * count]
            subprocess.run(["/usr/bin/python3", str(Path(__file__).resolve()),
                f"--gpus={count}", f"--teacher={teacher}", f"--initialization={args.initialization}",
                f"--report={report}"], check=True,
                env=dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(subset)))
            value = json.loads(report.read_text())
            value["devices"] = subset
            return value
        with ThreadPoolExecutor(max_workers=2) as executor:
            futures = [executor.submit(qualify_arm, i, teacher)
                       for i, teacher in enumerate(("hero", "none"))]
            arms = [future.result() for future in futures]
        result = {"passed": all(arm["passed"] for arm in arms), "teacher": "paired",
                  "gpu_count": args.gpus, "arms": arms, "games": sum(arm["games"] for arm in arms),
                  "checked_at_utc": time.time(), "job_id": os.environ.get("SLURM_JOB_ID"),
                  "step_id": os.environ.get("SLURM_STEP_ID")}
        atomic_json(args.report, result)
        print(json.dumps(result), flush=True)
        return
    for device in devices[:args.gpus]:
        subprocess.run([str(ROOT / "build" / CUDA_TEST_NAME)], check=True,
                       env=dict(os.environ, CUDA_VISIBLE_DEVICES=device))
    cycle = Cycle(gpus=args.gpus, initialization=args.initialization, teacher=args.teacher)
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
        if args.initialization == "random" and config.getint("policy", "num_layers") != POLICY_LAYERS:
            raise ValueError("Random trials must use the configured layer count")
        run = weights / "darkchess" / config["base"]["run_id"]
        initial = run / "0000000000000000.bin"
        initial_hash = validate_initialization(config, initial, args.initialization)
        if config.getint("base", "rollout_layout_version") != 2:
            raise ValueError("Qualification must use the fixed large-rollout layout")
        if args.teacher == "hero":
            if not config.getint("teacher", "enabled"):
                raise ValueError("Teacher regularization must be enabled")
            if (config.getint("sweep.train.teacher_coef0", "enabled") != 1
                    or config.getint("sweep.train.teacher_alpha", "enabled") != 1):
                raise ValueError("Protein must tune teacher KL strength and decay")
            if digest(config["teacher"]["model_path"]) != config["teacher"]["weights_sha256"]:
                raise ValueError("Teacher checkpoint changed")
            if config.getfloat("metrics", "train/teacher_unchanged") != 1:
                raise ValueError("Teacher weights were not frozen")
            kl = config.getfloat("metrics", "train/teacher_kl")
            if not math.isfinite(kl) or kl < -1e-5:
                raise ValueError("Invalid teacher KL loss")
            if not 0 < config.getfloat("train", "teacher_coef0") <= 1.000001 or config.getfloat("train", "teacher_alpha") < 0.25:
                raise ValueError("Teacher regularization must be capped and decay")
        elif (config.getint("teacher", "enabled") or config["teacher"]["model_path"] != "None"
                or config.getint("sweep.train.teacher_coef0", "enabled")
                or config.getint("sweep.train.teacher_alpha", "enabled")):
            raise ValueError("The baseline must not load or tune a teacher")
        if config.getint("env", "max_plies") != 10000:
            raise ValueError("Qualification must use the arena draw cap")
        updates = config.getint("metrics", "train/optimizer_updates")
        per_rollout = optimizer_updates_per_rollout(config)
        if updates != config.getint("metrics", "epoch") * per_rollout:
            raise ValueError("Unexpected learner optimizer-update count")
        epochs = config.getint("metrics", "epoch")
        beta = config.getfloat("metrics", "train/entropy_beta")
        expected_beta = config.getfloat("train", "beta0") / epochs**config.getfloat("train", "beta_alpha")
        if not math.isclose(beta, expected_beta, rel_tol=1e-6):
            raise ValueError("Logged entropy coefficient does not follow the requested power law")
        if args.teacher == "hero":
            coefficient = config.getfloat("metrics", "train/teacher_coef")
            expected = config.getfloat("train", "teacher_coef0") / epochs**config.getfloat("train", "teacher_alpha")
            if not math.isclose(coefficient, expected, rel_tol=1e-6):
                raise ValueError("Teacher coefficient did not follow the tuned schedule")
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
                       "optimizer_updates": updates, "optimizer_updates_per_rollout": per_rollout,
                       "teacher": args.teacher,
                       "teacher_kl": config.getfloat("metrics", "train/teacher_kl", fallback=0),
                       "teacher_coef0": config.getfloat("train", "teacher_coef0"),
                       "teacher_alpha": config.getfloat("train", "teacher_alpha"),
                       "initialization": args.initialization, "initial_weights_sha256": initial_hash})
    if {trial["gpu_offset"] for trial in trials} != set(range(args.gpus)):
        raise ValueError("Parallel trials did not use disjoint GPUs")
    if args.initialization == "random" and len({trial["initial_weights_sha256"] for trial in trials}) != 1:
        raise ValueError("Every trial must start from the same seeded random network")
    result = {"passed": True, "gpu_count": args.gpus, "trials": trials, "evaluation_backend": "cuda_fp32",
              "initialization": args.initialization, "initialization_seed": INITIALIZATION_SEED,
              "teacher": args.teacher,
              "search_profile": search_profile(args.initialization, args.teacher), "fixed_parameters": {"gamma": 1,
                  "total_agents": TOTAL_AGENTS, "minibatch_size": MINIBATCH_SIZE, "horizon": HORIZON},
              "games": sum(trial["games"] for trial in trials), "paragons": len(state["paragons"]),
              "threshold_stopped_after_trials": len(trials), "checked_at_utc": time.time(),
              "job_id": os.environ.get("SLURM_JOB_ID"), "step_id": os.environ.get("SLURM_STEP_ID")}
    atomic_json(args.report, result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
