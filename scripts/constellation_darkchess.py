#!/usr/bin/env python3
"""Populate PufferLib Constellation with Darkchess results and export an offline viewer."""
import argparse
import base64
import configparser
from datetime import datetime, timezone
import fcntl
import hashlib
import html
import io
import json
from pathlib import Path
import subprocess
import time

from darkchess_paragons import cycle_name

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / ".deps/constellation-web"


def encode(data):
    return base64.b64encode(data).decode("ascii")


def generate(args):
    lock_path = ROOT / "logs/constellation/refresh.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(json.dumps({"viewer_status": "refresh_already_running"}), flush=True)
            return
        status_path = ROOT / "logs/darkchess_paragons/status.json"
        status = json.loads(status_path.read_text()) if status_path.exists() else {}
        if getattr(args, "all_arms", False) and args.logs is None and status.get("arms"):
            for arm in status["arms"]:
                options = argparse.Namespace(**vars(args))
                options.logs = Path(arm["cycle_directory"])
                name = "darkchess_paragons" if arm["teacher"] == "hero" else "darkchess_baseline"
                options.output = ROOT / "reports" / (name + "_constellation.html")
                _generate(options)
        else:
            _generate(args)


def _generate(args):
    logs = args.logs
    if logs is None:
        registry = ROOT / "logs/darkchess_paragons/registry.json"
        if registry.exists():
            state = json.loads(registry.read_text())
            status_path = registry.with_name("status.json")
            status = json.loads(status_path.read_text()) if status_path.exists() else {}
            if status.get("cycle") == state["cycle"] and status.get("cycle_directory"):
                logs = Path(status["cycle_directory"])
            else:
                logs = registry.parent / "cycles" / cycle_name(state,
                    status.get("initialization", "random"), status.get("teacher", "hero"))
        else:
            logs = ROOT / "logs/darkchess_selfplay" if (ROOT / "logs/darkchess_selfplay/league.json").exists() else ROOT / "logs/darkchess_continuous"
    cache_path = ROOT / "resources/constellation/experiments.ini"
    raw_path = cache_path.with_name("experiments.raw.ini")
    subprocess.run([str(ROOT / "build/cache_data"), "--full", "--log-root", str(logs.resolve()),
                    "--output", str(raw_path)], cwd=ROOT, check=True)
    cache = configparser.ConfigParser(interpolation=None)
    cache.optionxform = str
    cache.read(raw_path)
    if not cache.sections():
        print(json.dumps({"viewer_status": "waiting_for_first_completed_trial", "source_logs": str(logs)}), flush=True)
        return
    if cache.sections() != ["darkchess"]:
        raise ValueError("Expected exactly one Darkchess dataset")
    data = cache["darkchess"]
    score_key = args.metric or ("selfplay/paragon_min_score" if "selfplay/paragon_min_score" in data else
        "selfplay/league_score" if "selfplay/league_score" in data else "selfplay/bot_ladder_perf")
    is_paragon = score_key == "selfplay/paragon_min_score"
    is_league = score_key == "selfplay/league_score"
    metric_name = "worst-opponent" if is_paragon else "self-play" if is_league else "baseline"
    opponent_description = "four frozen trained neural opponents" if is_league else "uniform and greedy bots"
    reduction = "mean"
    pool = None
    if is_paragon:
        pool = json.loads((logs / "manifest.json").read_text())
        opponent_description = f'all {len(pool["opponents"])} archived paragons, including hero {pool["hero_id"]}'
        reduction = "minimum"
    scores = [float(v) for v in data[score_key].split(",")]
    if not scores or not all(0 <= x <= 1 for x in scores):
        raise ValueError("Invalid evaluation scores")
    for key, value in data.items():
        if len(value.split(",")) != len(scores):
            raise ValueError(f"Inconsistent Constellation column: {key}")
    # The stock browser viewer exposes fixed perf/score axes. Bind them to the
    # sweep objective, retaining training statistics under explicit names.
    data["training/perf"] = data["env/perf"]
    data["training/score"] = data["env/score"]
    data["env/perf"] = data[score_key]
    data["env/score"] = data[score_key]
    stream = io.StringIO()
    stream.write(f"# PufferLib Constellation: perf/score display {score_key}.\n")
    stream.write("# Original training metrics remain in training/perf and training/score.\n")
    cache.write(stream)
    cache_bytes = stream.getvalue().encode()
    temp = cache_path.with_suffix(".tmp")
    temp.write_bytes(cache_bytes)
    temp.replace(cache_path)

    output = (args.output or ROOT / "reports" / ("darkchess_paragons_constellation.html" if is_paragon else
        "darkchess_selfplay_constellation.html" if is_league else "darkchess_constellation.html")).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    javascript = (WEB / "game.js").read_text().replace("</script", "<\\/script")
    wasm = (WEB / "game.wasm").read_bytes()
    resources = (WEB / "game.data").read_bytes()
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    refresh_seconds = args.browser_refresh or args.watch
    refresh = f'<meta http-equiv="refresh" content="{refresh_seconds}">' if refresh_seconds else ""
    document = f'''<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">{refresh}
<title>Darkchess · Puffer Constellation</title>
<style>body{{margin:0;background:#061818;color:#dcebea;font:14px/1.5 system-ui,sans-serif}}
header{{padding:16px 24px;border-bottom:1px solid #204747}}h1{{font-size:23px;margin:0 0 5px}}
p{{margin:5px 0}}a{{color:#63cecd}}.meta{{color:#9aafae;font-size:12px}}
canvas{{display:block;max-width:100%;height:auto;outline:none;margin:auto}}#status{{color:#f4cf92}}
details{{margin:16px 24px}}pre{{white-space:pre-wrap;font-size:11px;max-height:220px;overflow:auto}}</style>
</head><body><header><h1>Puffer Constellation · Darkchess</h1>
<p>{len(scores)} evaluated checkpoints · Best {metric_name} score {max(scores):.2%} · Snapshot {now}</p>
<p class="meta">PufferLib's built-in viewer. The perf and score axes show {reduction} game score against {opponent_description} (0–1).
Choose X/Y/Z and color axes, set filters, and right-click a point for details. Drag a 3D plot to rotate.</p>
<p class="meta">The stock viewer exposes standard PPO hyperparameters; custom beta parameters remain in the exported INI data.</p>
<p id="status">Loading Constellation…</p></header>
<canvas id="canvas" tabindex="0" oncontextmenu="event.preventDefault()" aria-label="Constellation experiment plots"></canvas>
<details><summary>Viewer log and provenance</summary><pre id="output"></pre>
<p class="meta">Viewer assets from <a href="https://puffer.ai/constellation.html">PufferAI's official Constellation build</a>.
The experiment cache is generated locally from our completed trial logs. No network is needed to view this file.</p></details>
<script>
function unpack(s){{const b=atob(s);const out=new Uint8Array(b.length);for(let i=0;i<b.length;i++)out[i]=b.charCodeAt(i);return out;}}
const experimentBytes=unpack('{encode(cache_bytes)}');
const resourceBytes=unpack('{encode(resources)}');
function viewerLog(text){{console.log(text);document.getElementById('output').textContent+=text+'\\n';}}
var Module={{canvas:document.getElementById('canvas'),wasmBinary:unpack('{encode(wasm)}'),
getPreloadedPackage:()=>resourceBytes.buffer,
print:(...args)=>viewerLog(args.join(' ')),printErr:(...args)=>viewerLog(args.join(' ')),
onRuntimeInitialized:()=>{{FS.writeFile('/resources/constellation/experiments.ini',experimentBytes);
window.darkchessCacheLoaded={len(scores)};viewerLog('Darkchess dataset loaded: {len(scores)} completed trials');
document.getElementById('status').textContent='Ready · '+{len(scores)}+' completed trials';}},
onAbort:reason=>{{document.getElementById('status').textContent='Viewer error: '+reason;}}}};
document.addEventListener('keydown',e=>{{if(e.key==='Tab'){{e.preventDefault();Module.canvas.focus();}}}},true);
function saveFileFromMEMFSToDisk(path,name){{const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([FS.readFile(path)]));a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000);}}
</script><script>{javascript}</script></body></html>'''
    temporary = output.with_suffix(".tmp")
    temporary.write_text(document)
    temporary.replace(output)
    manifest = {"generated_at": now, "trials": len(scores), "best_score": max(scores), "metric_name": metric_name,
                "cache_sha256": hashlib.sha256(cache_bytes).hexdigest(),
                "viewer_assets": json.loads((WEB / "provenance.json").read_text()),
                "perf_axis": score_key, "source_logs": str(logs.resolve()),
                "browser_refresh_seconds": refresh_seconds}
    if pool is not None:
        manifest.update(league_id=pool["id"], hero_id=pool["hero_id"],
                        opponents=[x["paragon_id"] for x in pool["opponents"]])
    league_record = logs / "league.json"
    if is_league and league_record.exists():
        league = json.loads(league_record.read_text())
        manifest.update(league_id=league["id"], games_per_opponent=league["games_per_opponent"],
                        opponents=[x["run_id"] for x in league["anchors"]])
    manifest_path = output.with_suffix(".json")
    temporary = manifest_path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(manifest, indent=2) + "\n")
    temporary.replace(manifest_path)
    print(json.dumps({"viewer": str(output), "trials": len(scores), "best_score": max(scores)}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs", type=Path, help="Default: the current paragon cycle, following promotions in watch mode")
    parser.add_argument("--metric", choices=["selfplay/paragon_min_score", "selfplay/league_score", "selfplay/bot_ladder_perf"])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--all-arms", action="store_true", help="Refresh both independent search dashboards")
    parser.add_argument("--watch", type=int, default=0)
    parser.add_argument("--browser-refresh", type=int, default=0,
                        help="Reload the browser every N seconds, including when generating a single cron snapshot")
    args = parser.parse_args()
    if args.watch and args.watch < 10:
        parser.error("--watch must be zero or at least 10 seconds")
    if args.browser_refresh and args.browser_refresh < 10:
        parser.error("--browser-refresh must be zero or at least 10 seconds")
    try:
        while True:
            generate(args)
            if not args.watch: break
            time.sleep(args.watch)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
