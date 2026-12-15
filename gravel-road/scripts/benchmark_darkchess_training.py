#!/usr/bin/python3
"""Measure larger batches and wider policies on an isolated allocated GPU."""
import argparse
import configparser
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import statistics
import subprocess
import time

from darkchess_paragons import Cycle, ROOT, TRAINER_NAME
from convert_darkchess_policy import convert
from evaluate_darkchess_paragons import atomic_json
from widen_darkchess_policy import widen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=4194304)
    parser.add_argument("--hero", help="Archived paragon ID to initialize from; default is the current hero")
    parser.add_argument("--cases", default="64:1024:4096,512:1024:4096,512:4096:16384,512:8192:32768,512:8192:65536,1024:4096:16384,1024:8192:32768")
    args = parser.parse_args()
    cycle = Cycle(initialization="hero", teacher="none")
    state = cycle.load()
    hero_id = args.hero or state["hero_id"]
    hero = next((p for p in state["paragons"] if p["paragon_id"] == hero_id), None)
    if hero is None:
        parser.error("Unknown archived paragon: " + hero_id)
    if args.steps < 1 or any(int(case.split(":")[0]) < hero["hidden"] for case in args.cases.split(",")):
        parser.error("Use a positive step budget and case widths at least as wide as the selected hero")
    source = Path(hero["weights"]).with_name("training_format2.bin")
    convert(hero["weights"], source, hero["hidden"], hero["layers"])
    tag = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    folder = ROOT / "logs/darkchess_sizing" / tag
    folder.mkdir(parents=True)
    report = {"started_at_utc": tag, "job_id": os.environ.get("SLURM_JOB_ID"),
              "hero": hero_id, "layers": hero["layers"], "paragons": len(state["paragons"]), "cases": []}
    base = cycle.arguments(state, 300)
    for spec in args.cases.split(","):
        hidden, agents, minibatch = map(int, spec.split(":"))
        name = f"bench_h{hidden}_a{agents}_m{minibatch}"
        initial = source if hidden == hero["hidden"] else source.with_name(f"training_format2_h{hidden}.bin")
        if hidden != hero["hidden"]:
            widen(source, initial, hero["hidden"], hero["layers"], hidden)
        values = {
            "base.run_id": name, "base.log_dir": folder,
            "base.checkpoint_dir": ROOT / "checkpoints/darkchess_sizing" / tag,
            "base.load_model_path": initial, "base.checkpoint_interval": 1000000,
            "base.gpu_offset": 0, "policy.hidden_size": hidden, "policy.num_layers": hero["layers"],
            "vec.total_agents": agents, "train.minibatch_size": minibatch,
            "train.total_timesteps": args.steps, "train.learning_rate": 0.00008,
            "train.gae_lambda": 0.92, "train.beta0": 0.0058, "train.beta_alpha": 1.268,
            "selfplay.eval_paragon_games": 32,
        }
        command = [str(ROOT / "build" / TRAINER_NAME), "train", *base,
                   *(f"--{key}={value}" for key, value in values.items())]
        case = {"name": name, "hidden": hidden, "agents": agents, "minibatch": minibatch,
                "parameters": initial.stat().st_size // 4, "command": command}
        print(json.dumps({"benchmark_started": name}), flush=True)
        started = time.monotonic()
        with (folder / (name + ".power.csv")).open("w") as telemetry, \
                (folder / (name + ".out")).open("w") as stdout, \
                (folder / (name + ".err")).open("w") as stderr:
            sampler = subprocess.Popen(["/usr/bin/nvidia-smi",
                "--query-gpu=timestamp,index,power.draw,utilization.gpu,memory.used",
                "--format=csv,noheader,nounits", "--loop-ms=200"], stdout=telemetry, stderr=subprocess.DEVNULL)
            process = subprocess.Popen(command, cwd=ROOT, stdout=stdout, stderr=stderr, start_new_session=True)
            try:
                case["exit_code"] = process.wait(timeout=300)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
                case["exit_code"] = 124
            finally:
                sampler.terminate()
                sampler.wait(timeout=5)
        case["elapsed_seconds"] = time.monotonic() - started
        samples = []
        with (folder / (name + ".power.csv")).open() as stream:
            for row in csv.reader(stream):
                if len(row) == 5:
                    try: samples.append(tuple(float(value.strip()) for value in row[2:]))
                    except ValueError: pass
        active = [sample for sample in samples if sample[1] >= 50]
        if samples:
            case.update(mean_power_w=statistics.mean(p for p, _, _ in samples),
                        active_mean_power_w=statistics.mean(p for p, _, _ in active) if active else None,
                        peak_power_w=max(p for p, _, _ in samples),
                        peak_vram_mib=max(m for _, _, m in samples))
        if case["exit_code"] == 0:
            config = configparser.ConfigParser(interpolation=None)
            path = folder / "darkchess" / (name + ".ini")
            config.read(path)
            metrics = dict(config["metrics"])
            case["config"] = str(path)
            case["metrics"] = metrics
            case["training_sps"] = float(metrics["agent_steps"]) / float(metrics["uptime"])
            case["last_window_sps"] = float(metrics["sps"])
            case["evaluation_seconds"] = float(metrics["selfplay/paragon_eval_seconds"])
            case["evaluation_games"] = int(float(metrics["selfplay/paragon_games"]))
        else:
            case["error"] = (folder / (name + ".err")).read_text()[-1500:]
        report["cases"].append(case)
        atomic_json(folder / "results.json", report)
        atomic_json(ROOT / "reports/darkchess_sizing_training.json", report)
        print(json.dumps({key: value for key, value in case.items() if key not in ("command", "metrics")}), flush=True)


if __name__ == "__main__":
    main()
