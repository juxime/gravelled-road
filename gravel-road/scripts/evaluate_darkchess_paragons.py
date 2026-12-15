#!/usr/bin/python3
"""Evaluate every archived paragon in bounded batches; return the worst score."""
import configparser
import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
BINARY = ROOT / "build/evaluate_darkchess_league"
GPU_BINARY = ROOT / "build/evaluate_darkchess_gpu_long"
MAGIC = 0x44435031


class ParagonResult(ctypes.Structure):
    _fields_ = [("magic", ctypes.c_uint32), ("opponents", ctypes.c_int),
                ("games_per_opponent", ctypes.c_int), ("league_id", ctypes.c_char * 65),
                ("minimum", ctypes.c_double), ("mean", ctypes.c_double),
                ("hero", ctypes.c_double)]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    with temporary.open("w") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
    fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def identity(manifest):
    keys = ("paragon_id", "run_id", "hidden", "layers", "weights_sha256")
    return {"format": 1, "coefficient": manifest["coefficient"],
            "max_plies": manifest["max_plies"], "hero_id": manifest["hero_id"],
            "opponents": [{key: p[key] for key in keys} for p in manifest["opponents"]]}


def manifest_id(manifest):
    return hashlib.sha256(json.dumps(identity(manifest), sort_keys=True).encode()).hexdigest()


def make_manifest(opponents, hero_id, coefficient=0.001, max_plies=10000):
    manifest = {"format": 1, "coefficient": coefficient, "max_plies": max_plies,
                "hero_id": hero_id, "opponents": opponents}
    manifest["id"] = manifest_id(manifest)
    return manifest


def validate_manifest(manifest, verify_weights=True):
    if manifest.get("format") != 1 or manifest.get("id") != manifest_id(manifest):
        raise ValueError("Paragon manifest identity changed")
    opponents = manifest["opponents"]
    ids = [p["paragon_id"] for p in opponents]
    if not ids or len(set(ids)) != len(ids) or manifest["hero_id"] not in ids:
        raise ValueError("Need distinct paragon IDs and a registered hero")
    if not math.isfinite(manifest["coefficient"]) or manifest["coefficient"] <= 0:
        raise ValueError("Invalid entropy conditioning")
    if not 1 <= manifest["max_plies"] <= 10000:
        raise ValueError("Invalid game length")
    for p in opponents:
        if not p["paragon_id"] or any(ch not in "abcdefghijklmnopqrstuvwxyz0123456789_-" for ch in p["paragon_id"]):
            raise ValueError("Invalid paragon ID")
        if not isinstance(p["hidden"], int) or not 8 <= p["hidden"] <= 2048 or p["hidden"] % 8:
            raise ValueError("Invalid hidden width")
        if not isinstance(p["layers"], int) or not 1 <= p["layers"] <= 16:
            raise ValueError("Invalid layer count")
        if verify_weights and digest(p["weights"]) != p["weights_sha256"]:
            raise ValueError("Archived paragon weights changed: " + p["paragon_id"])
    return manifest


def evaluate(weights, hidden, layers, manifest_path, games, seed, threads, report_path,
             *, backend="cpu", gpu_offset=0):
    if games < 2 or games > 1_000_000 or games % 2 or not 0 <= seed < 2**31 - 808 or not 1 <= threads <= 8:
        raise ValueError("Invalid game count, seed, or CPU thread count")
    if backend not in ("cpu", "cuda") or not isinstance(gpu_offset, int) or gpu_offset < 0:
        raise ValueError("Invalid evaluation backend or GPU offset")
    manifest = validate_manifest(json.loads(Path(manifest_path).read_text()))
    opponents = manifest["opponents"]
    results = []
    with tempfile.TemporaryDirectory(prefix="darkchess-paragons-") as temporary:
        for start in range(0, len(opponents), 8):
            group = opponents[start:start + 8]
            group_id = hashlib.sha256(f'{manifest["id"]}:{start}'.encode()).hexdigest()
            config = configparser.ConfigParser(interpolation=None)
            config["league"] = {"id": group_id, "coefficient": str(manifest["coefficient"]),
                                "max_plies": str(manifest["max_plies"])}
            for opponent in group:
                config["opponent." + opponent["paragon_id"]] = {
                    "weights": str(Path(opponent["weights"]).resolve()),
                    "hidden_size": str(opponent["hidden"]), "num_layers": str(opponent["layers"]),
                    "sha256": opponent["weights_sha256"]}
            ini = Path(temporary) / "batch.ini"
            output = Path(temporary) / "batch.json"
            with ini.open("w") as stream:
                config.write(stream)
            group_seed = (seed + start * 101) % (2**31 - 808)
            binary = GPU_BINARY if backend == "cuda" else BINARY
            subprocess.run([str(binary), str(Path(weights).resolve()), str(hidden), str(layers),
                            str(ini), str(games), str(group_seed), str(threads), str(output)], check=True,
                           env=dict(os.environ, DARKCHESS_EVAL_GPU_OFFSET=str(gpu_offset)))
            batch = json.loads(output.read_text())
            if backend == "cuda" and (batch.get("backend") != "cuda_fp32" or batch.get("gpu_offset") != gpu_offset):
                raise ValueError("Evaluation did not use the assigned CUDA device")
            if batch["league_id"] != group_id or batch["games_per_opponent"] != games or len(batch["opponents"]) != len(group):
                raise ValueError("Incomplete or mismatched paragon evaluation")
            for opponent, result in zip(group, batch["opponents"]):
                total = result["wins"] + result["draws"] + result["losses"]
                score = (result["wins"] + 0.5 * result["draws"]) / games
                if result["name"] != opponent["paragon_id"] or total != games or result["invalids"] != 0:
                    raise ValueError("Invalid paragon match result")
                if sum(result["white"]) != games // 2 or sum(result["black"]) != games // 2:
                    raise ValueError("Colors were not balanced")
                if not math.isfinite(result["score"]) or abs(result["score"] - score) > 1e-10:
                    raise ValueError("Inconsistent paragon score")
                results.append(dict(result, score=score, paragon_id=opponent["paragon_id"],
                                    weights_sha256=opponent["weights_sha256"],
                                    is_hero=opponent["paragon_id"] == manifest["hero_id"]))
    scores = [r["score"] for r in results]
    report = {"format": 1, "backend": "cuda_fp32" if backend == "cuda" else "cpu_fp32",
              "gpu_offset": gpu_offset if backend == "cuda" else None,
              "league_id": manifest["id"], "candidate_sha256": digest(weights),
              "candidate_weights": str(Path(weights).resolve()), "hidden": hidden, "layers": layers,
              "games_per_opponent": games, "total_games": games * len(results), "seed": seed,
              "coefficient": manifest["coefficient"], "minimum_score": min(scores),
              "mean_score": sum(scores) / len(scores),
              "hero_score": next(r["score"] for r in results if r["is_hero"]),
              "opponents": results}
    atomic_json(report_path, report)
    return report


def evaluate_gpu(*args):
    return evaluate(*args, backend="cuda",
                    gpu_offset=int(os.environ.get("DARKCHESS_EVAL_GPU_OFFSET", "0")))


def write_summary(result, fd):
    summary = ParagonResult(MAGIC, len(result["opponents"]), result["games_per_opponent"],
                            result["league_id"].encode(), result["minimum_score"],
                            result["mean_score"], result["hero_score"])
    data = bytes(summary)
    while data:
        written = os.write(fd, data)
        data = data[written:]
    os.close(fd)


def main(backend="cpu"):
    if len(sys.argv) not in (9, 10):
        raise SystemExit("Usage: paragon_eval WEIGHTS HIDDEN LAYERS MANIFEST.json GAMES SEED THREADS REPORT.json [RESULT_FD]")
    result = evaluate(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4],
                      int(sys.argv[5]), int(sys.argv[6]), int(sys.argv[7]), sys.argv[8],
                      backend=backend, gpu_offset=int(os.environ.get("DARKCHESS_EVAL_GPU_OFFSET", "0")))
    if len(sys.argv) == 10:
        fd = int(sys.argv[9])
        if fd < 3:
            raise ValueError("Invalid result file descriptor")
        write_summary(result, fd)


if __name__ == "__main__":
    main()
