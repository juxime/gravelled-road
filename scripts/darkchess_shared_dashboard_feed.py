#!/usr/bin/env python3
"""Publish existing shared-league telemetry to a private Sites dashboard.

No games, GPU queries, or training changes. Service credentials are accepted only
as one JSON line on stdin and remain in memory; they never enter logs or payloads.
Without --site, print one schema-2 snapshot for local inspection.
"""
import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

from darkchess_shared_dashboard import METHODS, snapshot

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_STATE = ROOT / "logs/shared_league"


def timestamp(seconds=None):
    value = datetime.now(timezone.utc) if seconds is None else datetime.fromtimestamp(seconds, timezone.utc)
    return value.isoformat()


def matchup(row):
    """Whitelist public evaluation fields; never copy checkpoint paths."""
    return {key: row[key] for key in
            ("name", "wins", "draws", "losses", "score", "white", "black", "invalids", "mean_plies")
            if key in row}


def allocation_status(workers):
    job=workers.get('reconstruction',{}).get('job')
    if not job or not str(job).isdigit():return None
    try:
        result=subprocess.run(['squeue','-j',str(job),'-h','-o','%T|%R'],
            capture_output=True,text=True,timeout=5)
        if result.returncode or not result.stdout.strip():return None
        state,_,reason=result.stdout.strip().splitlines()[0].partition('|')
        return dict(state=state,reason=reason)
    except (OSError,subprocess.TimeoutExpired):return None


def apply_allocation(worker,allocation):
    if (allocation and allocation['state']=='PENDING' and not worker.get('pausedByUser')
            and worker['status'] in ('training','starting','evaluating','restarting',
                                      'pretraining','preparing_pretraining_data')):
        worker['lastReportedStatus']=worker['status']
        worker.update(status='queued',queueReason=allocation['reason'])
        worker['metrics']['SPS']=0


class Collector:
    def __init__(self, folder):
        self.folder = Path(folder).resolve()
        self.cache = {}

    def report(self, value):
        if not value:
            return None
        path = Path(value).resolve()
        if not path.is_relative_to(self.folder) or not path.is_file():
            return None
        signature = (path.stat().st_mtime_ns, path.stat().st_size)
        if self.cache.get(path, (None,))[0] != signature:
            self.cache[path] = (signature, json.loads(path.read_text()))
        return self.cache[path][1]

    def snapshot(self):
        # The existing collector handles training tails and bounded evaluation
        # histories. GPU querying is explicitly disabled for this cheap feed.
        data = snapshot(self.folder, include_gpu=False)
        state = json.loads((self.folder / "registry.json").read_text())
        now = data["at"]
        allocation=allocation_status(data['workers'])
        for method in METHODS:
            directory = self.folder / "workers" / method
            worker = data["workers"][method]
            raw=json.loads((directory/'worker.json').read_text())
            worker['learningRate']=raw.get('learning_rate',state.get('learning_rate'))
            worker['entropyCoefficient']=worker.get('metrics',{}).get('train/entropy_beta',raw.get('entropy_coefficient'))
            pure=state.get('engine_opponent',{}).get('pure_evaluations',{}).get(method)
            if pure:
                worker['pureStockfish']={k:pure[k] for k in ('wins','games','at','depth','nodes','skill')}
            opening=state.get('engine_opponent',{}).get('opening_last_evaluations',{}).get(method)
            if opening:
                worker['openingEvaluation']={k:opening[k] for k in ('at','moves','status')}
                for phase in ('probe','confirmation'):
                    row=opening.get(phase,{})
                    worker['openingEvaluation'][phase+'WinRate']=row['wins']/row['games'] if row.get('games') else None
            engine_check=state.get('engine_opponent',{}).get('last_evaluations',{}).get(method)
            if engine_check:
                worker['engineEvaluation']={k:engine_check[k] for k in ('at','level','move_probability','status')}
                for phase in ('probe','confirmation'):
                    row=engine_check.get(phase,{})
                    worker['engineEvaluation'][phase+'WinRate']=row['wins']/row['games'] if row.get('games') else None
            plan=raw.get('pretraining')
            if plan:
                worker['pretrainingSource']='fresh_stockfish' if plan.get('stockfish_weight')==1 else 'fresh_lc0' if plan.get('human_weight')==0 and plan.get('lc0_weight')==1 else 'mixed_expert_lc0'
            if plan and plan.get('status')!='complete':
                preparing=worker['status']=='preparing_pretraining_data'
                progress_path=Path(plan['dataset_manifest']).parent/'progress.json' if preparing else Path(plan['progress'])
                progress=json.loads(progress_path.read_text()) if progress_path.is_file() else {}
                manifest_path=Path(plan['dataset_manifest'])
                label_stats=progress if preparing else (json.loads(manifest_path.read_text()).get('statistics',{}) if manifest_path.is_file() else {})
                if not preparing and progress.get('statistics'):
                    label_stats=progress['statistics']
                check=progress
                checks_path=Path(plan['progress']).parent/'validation.jsonl'
                if checks_path.exists():
                    with checks_path.open('rb') as stream:
                        stream.seek(max(0,checks_path.stat().st_size-32768))
                        lines=stream.read().splitlines()
                    for line in reversed(lines):
                        try:check=json.loads(line);break
                        except (ValueError,UnicodeError):continue
                modified=progress_path.stat().st_mtime if progress_path.is_file() else None
                worker.update(variant='pretrained_reconstruction',algorithm='reconstruction',
                    displayName='Pretrained reconstruction',metrics={},history=[],last=None,
                    pretraining={'stage':'labeling' if preparing else 'training',
                        'gamesProcessed':progress.get('games_processed',label_stats.get('games_saved',0)),
                        'gamesTotal':label_stats.get('selected_games',0),
                        'humanLabels':label_stats.get('human_labels',0),'teacherLabels':label_stats.get('teacher_labels',0),
                        'updates':progress.get('updates',0),'bestValidationCE':progress.get('best_validation_ce'),
                        'mode':worker['pretrainingSource'],
                        'teacherName':progress.get('teacher_name',plan.get('teacher_name','Lc0')),
                        'teacherAccuracy':check.get('validation',{}).get('teacher_accuracy'),
                        'freshPositionsPerSecond':label_stats.get('teacher_labels',0)/max(progress.get('phase_elapsed_seconds',progress.get('elapsed_seconds',0)),1),
                        'expertAccuracy':check.get('expert_validation',{}).get('human_accuracy'),
                        'expertReferenceAccuracy':progress.get('expert_reference',{}).get('human_accuracy'),
                        'lc0Accuracy':check.get('validation',{}).get('teacher_accuracy'),
                        'freshAccuracy':progress.get('fresh_pretraining_accuracy'),
                        'expertBadChecks':progress.get('expert_bad_checks',0),
                        'targetAccuracy':progress.get('target_accuracy',plan.get('target_accuracy',.8)),
                        'continueUntilTarget':plan.get('continue_until_target',False),
                        'learningRate':progress.get('learning_rate'),
                        'maximumHours':None if plan.get('continue_until_target') else (plan.get('maximum_gpu_seconds') or 21600)/3600})
            active_path = directory / "active.json"
            active = json.loads(active_path.read_text()) if active_path.exists() else {}
            metrics_path = Path(active.get("metrics", directory / "missing.jsonl")).resolve()
            modified = metrics_path.stat().st_mtime if metrics_path.is_relative_to(self.folder) and metrics_path.is_file() else None
            worker["metricsUpdatedAt"] = timestamp(modified) if modified is not None else None
            worker["metricsAgeSeconds"] = max(0, now - modified) if modified is not None else None
            worker["stale"] = modified is None or now - modified > 180
            worker['pausedByUser']=method not in state.get('ppo_enabled_workers',METHODS) and not worker.get('pretraining')
            if worker['pausedByUser']:
                worker['status']='paused';worker['stale']=False
                worker['metrics']['SPS']=0
            if worker.get('pretraining'):
                phase_path=Path(plan['dataset_manifest']).parent/'progress.json' if preparing else Path(plan['progress'])
                phase_modified=phase_path.stat().st_mtime if phase_path.is_file() else None
                worker['metricsUpdatedAt']=timestamp(phase_modified) if phase_modified else None
                worker['metricsAgeSeconds']=max(0,now-phase_modified) if phase_modified else None
                worker['stale']=phase_modified is None or now-phase_modified>600
            apply_allocation(worker,allocation)
            last = worker.get("last")
            report = self.report(last.get("probe")) if last else None
            if last:
                worker["last"] = {key: value for key, value in last.items() if key != "probe"}
            worker["evaluation"] = None
            if report:
                worker["evaluation"] = {
                    "at": report.get("at", last.get("at")),
                    "poolVersion": last.get("pool_version"),
                    "currentPool": last.get("pool_version") == state["version"],
                    "games": report["games_per_opponent"],
                    "opponents": [matchup(row) for row in report["opponents"]],
                }
        archive = []
        for bot in state["archive"]:
            confirmation = bot.get("confirmation", {})
            games = confirmation.get("games_per_opponent")
            rows = confirmation.get("opponents", [])
            archive.append({
                "id": bot["id"], "method": bot.get("method", "baseline"),
                "createdAt": bot["created_at"], "steps": bot.get("worker_steps", bot.get("total_steps")),
                "poolMember": bot["id"] in state["pool"], "games": games,
                "minimumWinRate": min((row["wins"] / games for row in rows), default=None) if games else None,
                "matchups": [matchup(row) for row in rows],
            })
        data.update(schema=2, updatedAt=timestamp(now), stateUpdatedAt=state.get("updated_at"),allocation=allocation,
                    threshold=state["threshold"], randomShare=0, currentPool=data["pool"], archive=archive,
                    configuration={"recent": 4, "older": 4, "probeGames": state["probe_games"],
                                   "confirmationGames": state["confirmation_games"],
                                   "reconstructionLambda": state["reconstruction_lambda"],
                                   "checkpointEvery": state["checkpoint_interval"] * state["total_agents"] * 64,
                                   'ppoWorkers':state.get('ppo_enabled_workers',list(METHODS)),
                                   'engineOpponent':{k:state['engine_opponent'][k] for k in ('id','share','opening_share','opening_moves','opening_adaptive','opening_increment','opening_threshold','move_probability','depth','nodes','adaptive','level','threshold','increment','cycle_enabled','cycle','cycle_ceiling','skill','fallback','follow_frozen_method') if k in state['engine_opponent']} if state.get('engine_opponent') else None})
        return data


class NoRedirect(urllib.request.HTTPRedirectHandler):
    # Keep the service token scoped to the supplied HTTPS origin.
    def redirect_request(self, request, fp, code, msg, headers, newurl):
        return None


def request_site(site, token, route, payload=None):
    request = urllib.request.Request(
        site + route, data=payload,
        headers={"Content-Type": "application/json", "OAI-Sites-Authorization": "Bearer " + token},
        method="POST" if payload is not None else "GET")
    with urllib.request.build_opener(NoRedirect()).open(request, timeout=20) as response:
        if response.status != 200:
            raise RuntimeError("Unexpected HTTP status")
        return response.read()


def error_info(error):
    # A numeric response code is useful for diagnosis without exposing request
    # headers, credentials, URLs, or potentially sensitive response bodies.
    result = {"error": type(error).__name__}
    if isinstance(error, urllib.error.HTTPError):
        result["httpStatus"] = error.code
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", type=Path, default=DEFAULT_STATE)
    parser.add_argument("--site")
    parser.add_argument("--interval", type=int, default=60)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--daemon", action="store_true")
    mode.add_argument("--once", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.interval < 5:
        parser.error("Use an interval of at least five seconds")
    collector = Collector(args.state)
    if not args.site:
        if args.daemon or args.check:
            parser.error("--daemon and --check require --site")
        print(json.dumps(collector.snapshot(), allow_nan=False))
        return 0
    parsed = urllib.parse.urlsplit(args.site)
    if parsed.scheme != "https" or not parsed.netloc or parsed.username or parsed.password or parsed.query or parsed.fragment:
        parser.error("Use an HTTPS Site without credentials, query, or fragment")
    site = args.site.rstrip("/")
    try:
        token = json.loads(sys.stdin.readline())["service_token"]
        if not isinstance(token, str) or not token or "\r" in token or "\n" in token:
            raise ValueError()
    except (KeyError, TypeError, ValueError):
        print(json.dumps({"status": "failed", "error": "InvalidStdinCredential"}), flush=True)
        return 1
    if args.check:
        try:
            result = json.loads(request_site(site, token, "/api/live"))
            print(json.dumps({"status": "available", "schema": result.get("schema"),
                              "updatedAt": result.get("updatedAt"),
                              "workers": {name: result.get("workers", {}).get(name, {}).get("status") for name in METHODS}}))
            return 0
        except Exception as error:
            print(json.dumps({"status": "failed", **error_info(error)}), flush=True)
            return 1
    # Lock before forking so the caller can tell if a publisher already exists.
    with (collector.folder / "shared-dashboard-publisher.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(json.dumps({"status": "already_running"}), flush=True)
            return 0
        if args.daemon:
            pid = os.fork()
            if pid:
                print(json.dumps({"publisher_pid": pid, "host": socket.gethostname(), "interval": args.interval}), flush=True)
                return 0
            os.setsid()
            log = os.open(collector.folder / "shared-dashboard-publisher.log", os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
            empty = os.open(os.devnull, os.O_RDONLY)
            os.dup2(empty, 0)
            os.dup2(log, 1)
            os.dup2(log, 2)
            os.close(empty)
            os.close(log)
        while True:
            try:
                payload = json.dumps(collector.snapshot(), allow_nan=False).encode()
                request_site(site, token, "/api/ingest", payload)
                print(json.dumps({"at": timestamp(), "status": "updated", "bytes": len(payload)}), flush=True)
                if args.once:
                    return 0
            except Exception as error:
                # Exception details may contain request metadata; keep the safe fields.
                print(json.dumps({"at": timestamp(), "status": "retrying" if not args.once else "failed",
                                  **error_info(error)}), flush=True)
                if args.once:
                    return 1
            time.sleep(args.interval)


if __name__ == "__main__":
    sys.exit(main())
