#!/usr/bin/env python3
"""Read-only training telemetry; optionally push to an owner-private Sites dashboard.

Service authorization is accepted over stdin and stays in process memory.
No checkpoint weights, credentials, or filesystem paths enter the published data.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_STATE = ROOT / "logs/darkchess_checkpoint_league"


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def short_number(number, suffix=""):
    return float(number) * {"": 1, "K": 1000, "M": 1000000, "B": 1000000000}[suffix]


def parse_training(text):
    result = {}
    for key, label in (("steps", "Steps"), ("sps", "SPS"), ("epoch", "Epoch"),
                       ("trainingWinRate", "wins"), ("invalidRate", "invalids"),
                       ("episodeLength", "episode_length")):
        matches = re.findall(r"\b" + label + r"\s+([0-9.]+)([KMB]?)", text)
        if matches:
            result[key] = short_number(*matches[-1])
    matches = re.findall(r"GPU:\s*(\d+)%", text)
    if matches:
        result["gpuPercent"] = int(matches[-1])
    matches = re.findall(r"VRAM:\s*([0-9.]+)/([0-9.]+)G", text)
    if matches:
        result["vramUsedGb"], result["vramTotalGb"] = map(float, matches[-1])
    return result


class Collector:
    def __init__(self, folder):
        self.folder = Path(folder).resolve()
        self.cache = {}

    def read_report(self, path):
        signature = (path.stat().st_mtime_ns, path.stat().st_size)
        if self.cache.get(path, (None,))[0] != signature:
            self.cache[path] = (signature, json.loads(path.read_text()))
        return self.cache[path][1]

    def snapshot(self):
        state = json.loads((self.folder / "registry.json").read_text())
        active_path = self.folder / "active.json"
        active = json.loads(active_path.read_text()) if active_path.exists() else {}
        training = {}
        log = Path(active.get("log", self.folder / "no-trainer-yet"))
        if log.exists() and log.resolve().is_relative_to(self.folder):
            with log.open("rb") as stream:
                stream.seek(max(0, log.stat().st_size - 64000))
                training = parse_training(stream.read().decode("utf-8", errors="replace"))
            training["at"] = datetime.fromtimestamp(log.stat().st_mtime, timezone.utc).isoformat()
        history = []
        latest = None
        initial_steps = state["archive"][0]["total_steps"] if state["archive"] else state["run_base_steps"]
        paths = sorted((self.folder / "evaluations").glob("check-*-probe/report.json"))[-1000:]
        for path in paths:
            report = self.read_report(path)
            checkpoint = int(Path(report["weights"]).stem)
            steps = report.get("total_steps", initial_steps if checkpoint == initial_steps
                               else initial_steps + checkpoint)
            at = report.get("at", datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat())
            history.append({"check": int(path.parent.name.split("-")[1]), "steps": steps, "at": at,
                            "games": report["games_per_opponent"],
                            "rates": {r["name"]: r["wins"] / report["games_per_opponent"]
                                      for r in report["opponents"]}})
            latest = report
        pool_ids = state["pool"]
        slots = [pool_ids[0]] + [(pool_ids[1:] or pool_ids)[i % max(1, len(pool_ids) - 1)]
                                 for i in range(7)] if pool_ids else []
        counts = Counter(slots[1:])
        archive = []
        for bot in state["archive"]:
            confirmation = bot["confirmation"]
            archive.append({"id": bot["id"], "createdAt": bot["created_at"], "steps": bot["total_steps"],
                            "minimumWinRate": min(r["wins"] / confirmation["games_per_opponent"]
                                                  for r in confirmation["opponents"]),
                            "games": confirmation["games_per_opponent"], "poolMember": bot["id"] in pool_ids,
                            "matchups": [{"id": r["name"], "wins": r["wins"], "draws": r["draws"],
                                          "losses": r["losses"]} for r in confirmation["opponents"]]})
        recent = {bot["id"] for bot in archive[-4:]}
        pool = [{"id": bot_id, "role": "newest" if i == 0 else "recent" if bot_id in recent else "older",
                 "share": 0.9 * ((0.5 if i == 0 else 0) + counts[bot_id] * 0.5 / 7)}
                for i, bot_id in enumerate(pool_ids)]
        evaluation = None
        if latest:
            evaluation = {"at": history[-1]["at"], "games": latest["games_per_opponent"],
                          "check": history[-1]["check"], "opponents": latest["opponents"]}
        rates = history[-1]["rates"] if history else {}
        minimum = min((rates[i] for i in pool_ids), default=None) if all(i in rates for i in pool_ids) else None
        job = {"id": active.get("job"), "state": "unknown", "node": None}
        if job["id"]:
            try:
                status = subprocess.run(["squeue", "-j", job["id"], "-h", "-o", "%T|%N|%M|%l"],
                                        capture_output=True, text=True, timeout=4)
                values = status.stdout.strip().split("|")
                if status.returncode == 0 and len(values) == 4:
                    job.update(state=values[0].lower(), node=values[1], runtime=values[2], limit=values[3])
                elif status.returncode == 0:
                    job["state"] = "finished"
            except (OSError, subprocess.TimeoutExpired):
                pass
        stopped = (self.folder / "STOP").exists()
        return {"schema": 1, "updatedAt": timestamp(), "stateUpdatedAt": state["updated_at"],
                "threshold": state["threshold"], "checks": state["checks"], "run": state["runs"],
                "totalSteps": max(state["total_steps"], state["run_base_steps"] + int(training.get("steps", 0))),
                "checkpointSteps": state["total_steps"], "minimumPoolWinRate": minimum,
                "training": training, "history": history, "evaluation": evaluation,
                "archive": archive, "pool": pool, "randomShare": 0.1,
                "architecture": {"hidden": state["hidden"], "layers": state["layers"], "parameters": 5999104},
                "job": job, "stopRequested": stopped,
                "configuration": {"recent": 4, "older": 4, "probeGames": state["probe_games"],
                                  "confirmationGames": state["confirmation_games"], "checkpointEvery": 6291456}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", type=Path, default=DEFAULT_STATE)
    parser.add_argument("--site")
    parser.add_argument("--interval", type=int, default=60)
    parser.add_argument("--daemon", action="store_true")
    args = parser.parse_args()
    collector = Collector(args.state)
    if not args.site:
        print(json.dumps(collector.snapshot(), allow_nan=False))
        return
    if not args.site.startswith("https://") or args.interval < 5:
        parser.error("Use an HTTPS Site and an interval of at least five seconds")
    credential = json.loads(sys.stdin.readline())
    token = credential["service_token"]
    if args.daemon:
        pid = os.fork()
        if pid:
            print(json.dumps({"publisher_pid": pid, "host": socket.gethostname(), "interval": args.interval}), flush=True)
            return
        os.setsid()
        log = os.open(args.state / "dashboard-publisher.log", os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        empty = os.open(os.devnull, os.O_RDONLY)
        os.dup2(empty, 0)
        os.dup2(log, 1)
        os.dup2(log, 2)
        os.close(empty)
        os.close(log)
    with (args.state / "dashboard-publisher.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            try:
                payload = json.dumps(collector.snapshot(), allow_nan=False).encode()
                request = urllib.request.Request(args.site.rstrip("/") + "/api/ingest", data=payload,
                            headers={"Content-Type": "application/json", "OAI-Sites-Authorization": "Bearer " + token},
                            method="POST")
                with urllib.request.urlopen(request, timeout=20) as response:
                    if response.status != 200:
                        raise RuntimeError("Unexpected HTTP status")
                print(json.dumps({"at": timestamp(), "status": "updated", "bytes": len(payload)}), flush=True)
            except Exception as error:
                # Error details can contain URLs or request headers; log only their type.
                print(json.dumps({"at": timestamp(), "status": "retrying", "error": type(error).__name__}), flush=True)
            time.sleep(args.interval)


if __name__ == "__main__":
    main()
