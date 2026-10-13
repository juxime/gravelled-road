#!/usr/bin/env python3
"""Export deduplicated Darkchess sweep results as interactive HTML, PNG, JSON and CSV."""
from __future__ import annotations

import argparse
import configparser
import csv
from datetime import datetime, timezone
import html
import io
import json
import math
import os
from pathlib import Path
import re
import time

ROOT = Path(__file__).resolve().parents[1]
PHASES = {"original": ("Original sweep", "#3975b7"), "continued": ("Continuation", "#cb6737")}
GREEN = "#267b65"
FIELDS = {
    "score": ("metrics", "selfplay/bot_ladder_perf"),
    "training_seconds": ("metrics", "uptime"),
    "steps": ("metrics", "agent_steps"),
    "hidden": ("policy", "hidden_size"),
    "layers": ("policy", "num_layers"),
    "learning_rate": ("train", "learning_rate"),
    "gamma": ("train", "gamma"),
    "gae_lambda": ("train", "gae_lambda"),
    "entropy_min": ("env", "entropy_min"),
    "entropy_max": ("env", "entropy_max"),
}


def score_limits(rows):
    low = max(0, min(50, 10 * math.floor(min(r["score"] for r in rows) * 10)))
    high = min(100, max(95, math.ceil(max(r["score"] for r in rows) * 100 + 3)))
    return low, high


def collect_runs(directories):
    runs = {}
    for directory in directories:
        for path in sorted(directory.glob("sweep_*.ini")):
            config = configparser.ConfigParser(interpolation=None)
            config.read(path)
            if not config.has_option("metrics", "selfplay/bot_ladder_perf"):
                continue
            run_id = config.get("base", "run_id")
            match = re.fullmatch(r"sweep_(\d+)_(\d+)", run_id)
            if not match:
                raise ValueError(f"Unrecognized run ID: {run_id}")
            row = {key: float(config.get(*location).replace("_", "")) for key, location in FIELDS.items()}
            if not all(math.isfinite(value) for value in row.values()):
                raise ValueError(f"Nonfinite metrics: {path}")
            if not 0 <= row["score"] <= 1 or row["training_seconds"] <= 0 or row["steps"] <= 0:
                raise ValueError(f"Invalid evaluation or cost: {path}")
            previous = runs.get(run_id)
            if previous and any(previous[key] != row[key] for key in FIELDS):
                raise ValueError(f"Conflicting duplicate result: {run_id}")
            checkpoint_base = config.get("base", "checkpoint_dir")
            row.update(run_id=run_id, trial=int(match[2]), timestamp_ms=int(match[1]),
                       phase="original" if "job_59199" in checkpoint_base else "continued",
                       config_path=str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path),
                       checkpoint_directory=str(Path(checkpoint_base) / "darkchess" / run_id))
            for key in ("hidden", "layers", "steps"):
                row[key] = int(row[key])
            row["model"] = f"{row['hidden']} × {row['layers']}"
            runs[run_id] = row
    rows = sorted(runs.values(), key=lambda row: (row["timestamp_ms"], row["run_id"]))
    if not rows:
        raise ValueError("No completed Darkchess trials found")
    best, seconds = 0.0, 0.0
    for row in rows:
        best = max(best, row["score"])
        seconds += row["training_seconds"]
        row["best_so_far"] = best
        row["cumulative_training_minutes"] = seconds / 60
    return rows


def atomic_write(path, data):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(data, encoding="utf-8")
    temp.replace(path)


def interactive_figures(rows):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    figure = make_subplots(rows=2, cols=2, vertical_spacing=0.19, horizontal_spacing=0.11,
        subplot_titles=("Evaluation score by trial", "Best score vs cumulative training time",
                        "Learning rate vs score", "Training budget vs score"))
    hover = ("<b>Trial %{customdata[0]}</b> · %{customdata[1]}<br>Score: %{customdata[2]:.2f}%"
             "<br>Model: %{customdata[3]}<br>Steps: %{customdata[4]:.2f}M"
             "<br>Learning rate: %{customdata[5]:.4g}<br>Entropy: %{customdata[6]:.4g}–%{customdata[7]:.4g}"
             "<br>Training: %{customdata[8]:.1f}s<extra></extra>")
    for phase, (label, color) in PHASES.items():
        subset = [row for row in rows if row["phase"] == phase]
        if not subset:
            continue
        custom = [[r["trial"], label, 100 * r["score"], r["model"], r["steps"] / 1e6,
                   r["learning_rate"], r["entropy_min"], r["entropy_max"], r["training_seconds"]]
                  for r in subset]
        for rr, cc, field, factor in [(1, 1, "trial", 1), (2, 1, "learning_rate", 1), (2, 2, "steps", 1e-6)]:
            figure.add_trace(go.Scatter(x=[r[field] * factor for r in subset],
                y=[100 * r["score"] for r in subset], mode="markers", name=label,
                legendgroup=phase, showlegend=rr == 1,
                marker=dict(color=color, size=10, opacity=0.88, line=dict(color="white", width=1)),
                customdata=custom, hovertemplate=hover), row=rr, col=cc)
    for cc, key in [(1, "trial"), (2, "cumulative_training_minutes")]:
        figure.add_trace(go.Scatter(x=[r[key] for r in rows], y=[100 * r["best_so_far"] for r in rows],
            mode="lines", name="Best so far", legendgroup="best", showlegend=cc == 1,
            line=dict(color=GREEN, width=2.5, shape="hv"),
            hovertemplate="Best score: %{y:.2f}%<extra></extra>"), row=1, col=cc)
    initial = [r for r in rows if r["phase"] == "original"]
    continued = [r for r in rows if r["phase"] == "continued"]
    if initial and continued:
        figure.add_vline(x=(initial[-1]["trial"] + continued[0]["trial"]) / 2,
                         line_dash="dot", line_color="#98a2b3", row=1, col=1,
                         annotation_text="Resumed", annotation_position="top right")
    figure.update_xaxes(title_text="Trial ID (zero-based)", row=1, col=1)
    figure.update_xaxes(title_text="Cumulative logged training minutes", row=1, col=2)
    figure.update_xaxes(title_text="Learning rate (log scale)", type="log", row=2, col=1)
    figure.update_xaxes(title_text="Agent steps (millions)", row=2, col=2)
    figure.update_yaxes(title_text="Score (%)", range=score_limits(rows))
    figure.update_layout(template="plotly_white", height=820,
        font=dict(family="Arial, sans-serif", size=13, color="#253447"),
        margin=dict(l=65, r=30, t=80, b=65),
        legend=dict(orientation="h", y=1.12, x=0), paper_bgcolor="white")

    dimensions = []
    for key, label, use_log in [("hidden", "Width", False), ("layers", "Layers", False),
                               ("learning_rate", "Learning rate", True),
                               ("gamma", "Gamma", False), ("gae_lambda", "GAE lambda", False),
                               ("entropy_min", "Entropy min", True), ("entropy_max", "Entropy max", True),
                               ("steps", "Steps (M)", False), ("score", "Score (%)", False)]:
        values = [r[key] for r in rows]
        if use_log:
            lo, hi = math.floor(math.log10(min(values))), math.ceil(math.log10(max(values)))
            dimensions.append(dict(label=label, values=[math.log10(v) for v in values],
                                   tickvals=list(range(lo, hi + 1)),
                                   ticktext=[f"{10 ** p:g}" for p in range(lo, hi + 1)]))
        else:
            factor = 1e-6 if key == "steps" else 100 if key == "score" else 1
            dimensions.append(dict(label=label, values=[v * factor for v in values]))
    parallel = go.Figure(go.Parcoords(dimensions=dimensions,
        line=dict(color=[100 * r["score"] for r in rows], colorscale="Viridis", showscale=True,
                  cmin=score_limits(rows)[0], cmax=score_limits(rows)[1], colorbar=dict(title="Score %")),
        labelfont=dict(size=12), tickfont=dict(size=11)))
    parallel.update_layout(template="plotly_white", height=440,
        margin=dict(l=70, r=75, t=80, b=50), font=dict(family="Arial, sans-serif"))
    return figure, parallel


def static_figure(rows, output, timestamp):
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/darkchess-matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.6), layout="constrained")
    for phase, (label, color) in PHASES.items():
        subset = [r for r in rows if r["phase"] == phase]
        for axis, field, factor in [(axes[0, 0], "trial", 1), (axes[1, 0], "learning_rate", 1),
                                     (axes[1, 1], "steps", 1e-6)]:
            axis.scatter([r[field] * factor for r in subset], [100 * r["score"] for r in subset],
                         c=color, s=42, edgecolors="white", linewidths=0.7, label=label, zorder=3)
    for axis, key in [(axes[0, 0], "trial"), (axes[0, 1], "cumulative_training_minutes")]:
        axis.step([r[key] for r in rows], [100 * r["best_so_far"] for r in rows],
                  where="post", c=GREEN, lw=2, label="Best so far")
    best = max(rows, key=lambda r: r["score"])
    axes[0, 0].annotate(f"Best: trial {best['trial']} · {best['score']:.2%}",
                      (best["trial"], best["score"] * 100),
                      xytext=(-8 if best["trial"] > rows[-1]["trial"] * 0.65 else 8, 10),
                      ha="right" if best["trial"] > rows[-1]["trial"] * 0.65 else "left",
                      textcoords="offset points", fontsize=9, color=GREEN)
    continued = [r for r in rows if r["phase"] == "continued"]
    initial = [r for r in rows if r["phase"] == "original"]
    if continued and initial:
        axes[0, 0].axvline((initial[-1]["trial"] + continued[0]["trial"]) / 2,
                          color="#98a2b3", lw=1, ls="--")
    panels = [(axes[0, 0], "Evaluation score by trial", "Trial ID (zero-based)"),
              (axes[0, 1], "Best score vs training time", "Cumulative logged training minutes"),
              (axes[1, 0], "Learning rate vs score", "Learning rate (log scale)"),
              (axes[1, 1], "Training budget vs score", "Agent steps (millions)")]
    for axis, title, xlabel in panels:
        axis.set(title=title, xlabel=xlabel, ylabel="Score (%)", ylim=score_limits(rows))
        axis.grid(alpha=0.16)
        axis.set_axisbelow(True)
    axes[1, 0].set_xscale("log")
    axes[0, 0].legend(loc="lower right", fontsize=8)
    fig.suptitle(f"Darkchess tuning · {len(rows)} completed trials\n"
                 "Score = mean game score against uniform and greedy opponents", fontsize=15)
    fig.supxlabel(f"Snapshot {timestamp} · Training time excludes evaluation and scheduling.",
                  fontsize=9, color="#667085")
    for extension in ("png", "svg"):
        temp = output.with_suffix("." + extension + ".tmp")
        fig.savefig(temp, format=extension, dpi=155, facecolor="white")
        temp.replace(output.with_suffix("." + extension))
    plt.close(fig)


def generate(args):
    import plotly.io as pio

    rows = collect_runs(args.logs)
    now = datetime.now(timezone.utc)
    timestamp = now.strftime("%Y-%m-%d %H:%M UTC")
    best = max(rows, key=lambda r: r["score"])
    output = args.output.resolve().with_suffix("")
    output.parent.mkdir(parents=True, exist_ok=True)
    report = {"generated_at": now.isoformat(), "completed_trials": len(rows),
              "continued_trials": sum(r["phase"] == "continued" for r in rows),
              "metric": "Mean game score vs uniform and greedy bots; 1024 target games per opponent",
              "historical_per_step_learning_curves_available": False, "best": best, "runs": rows}
    atomic_write(output.with_suffix(".json"), json.dumps(report, indent=2, allow_nan=False) + "\n")
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    atomic_write(output.with_suffix(".csv"), stream.getvalue())
    figure, parallel = interactive_figures(rows)
    config = {"responsive": True, "displaylogo": False,
              "toImageButtonOptions": {"format": "svg", "filename": "darkchess-training"}}
    plots = [pio.to_html(figure, full_html=False, include_plotlyjs=True, config=config, div_id="progress"),
             pio.to_html(parallel, full_html=False, include_plotlyjs=False, config=config, div_id="parameters")]
    table = []
    for row in sorted(rows, key=lambda r: r["score"], reverse=True):
        values = [row["trial"], PHASES[row["phase"]][0], f"{row['score']:.2%}", row["model"],
                  f"{row['steps']/1e6:.2f}", f"{row['training_seconds']:.1f}",
                  f"{row['learning_rate']:.5g}", f"{row['gamma']:.5f}", f"{row['gae_lambda']:.5f}",
                  f"{row['entropy_min']:.4g}", f"{row['entropy_max']:.4g}"]
        table.append("<tr>" + "".join(f"<td>{html.escape(str(v))}</td>" for v in values) + "</tr>")
    headings = ["Trial", "Phase", "Score", "Width × layers", "Steps (M)", "Training (s)",
                "Learning rate", "Gamma", "GAE λ", "Entropy min", "Entropy max"]
    refresh = f'<meta http-equiv="refresh" content="{args.watch}">' if args.watch else ""
    document = f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
{refresh}<title>Darkchess training runs</title>
<style>
body{{margin:0;background:#f3f5f8;color:#253447;font:15px/1.6 system-ui,sans-serif}}
main{{max-width:1260px;margin:32px auto;padding:0 20px}}h1{{font-size:30px;line-height:1.2;margin:8px 0}}
h2{{font-size:21px;margin-top:0}}p{{margin:8px 0}}.meta{{color:#667085;font-size:13px}}
.cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:16px;margin:24px 0}}
.card,section{{background:white;border:1px solid #dfe5ed;border-radius:10px;padding:22px;margin-bottom:20px}}
.card{{margin:0}}.card strong{{display:block;font-size:28px;color:#183955}}.card span{{color:#667085}}
.tablewrap{{overflow:auto}}table{{border-collapse:collapse;width:100%;font-size:13px;white-space:nowrap}}
th,td{{text-align:right;padding:10px;border-bottom:1px solid #e6eaf0}}th{{background:#f4f6f9;cursor:pointer}}
td:nth-child(2),th:nth-child(2){{text-align:left}}tr:hover{{background:#f4f8fc}}code{{font-size:13px}}
a{{color:#245f9c}}.eyebrow{{letter-spacing:.09em;font-size:12px;color:#667085;text-transform:uppercase}}
</style></head><body><main>
<div class="eyebrow">PufferLib · Single GPU · Darkchess</div><h1>Training runs</h1>
<p>One point per completed trial. Compare tuning progress, training cost, and hyperparameters.</p>
<p class="meta">Snapshot {timestamp}. Final score averages game score against uniform and greedy opponents.
Target: 1,024 evaluation games per opponent. Colors are randomized; policy entropy conditioning is 0.001.</p>
<div class="cards"><div class="card"><strong>{len(rows)}</strong><span>Completed trials</span></div>
<div class="card"><strong>{report['continued_trials']}</strong><span>Trials since resuming</span></div>
<div class="card"><strong>{best['score']:.2%}</strong><span>Best score · trial {best['trial']}</span></div>
<div class="card"><strong>{rows[-1]['cumulative_training_minutes']:.1f} min</strong><span>Logged training time</span></div></div>
<section><h2>Sweep progress</h2><p class="meta">Hover for trial details. Drag to zoom; double-click to reset.
Click legend entries to show or hide a series. Time excludes evaluation and queue delays.</p>{plots[0]}</section>
<section><h2>Hyperparameter comparison</h2><p class="meta">Drag along an axis to select a range, or drag its label to reorder.
Learning rate and entropy axes use log scales. These are observed associations, not isolated causal effects.</p>{plots[1]}</section>
<section><h2>All completed trials</h2><p class="meta">Sorted by score. Click a column to sort.
Trial IDs match the zero-based IDs in training logs.</p><div class="tablewrap"><table id="runs"><thead><tr>
{''.join('<th>'+html.escape(h)+'</th>' for h in headings)}</tr></thead><tbody>{''.join(table)}</tbody></table></div></section>
<section><h2>Data and refresh</h2><p>The current trainer records final results per trial.
Historical per-step loss, entropy, and learning curves are unavailable.</p>
<p><a href="{output.name}.csv">CSV</a> · <a href="{output.name}.json">JSON</a> ·
<a href="{output.name}.png">PNG</a> · <a href="{output.name}.svg">SVG</a></p>
<p class="meta">Regenerate with <code>.venv/bin/python scripts/plot_darkchess_runs.py</code>.
Add <code>--watch 30</code> to refresh the files and browser view every 30 seconds.</p></section>
</main><script>
document.querySelectorAll('#runs th').forEach((header,i)=>header.addEventListener('click',()=>{{
const tbody=document.querySelector('#runs tbody'); const rows=[...tbody.rows];
const direction=header.dataset.direction==='asc'?-1:1; header.dataset.direction=direction===1?'asc':'desc';
rows.sort((a,b)=>{{const x=a.cells[i].textContent,y=b.cells[i].textContent;
const nx=Number(x.replace('%','')),ny=Number(y.replace('%',''));
return direction*(Number.isFinite(nx)&&Number.isFinite(ny)?nx-ny:x.localeCompare(y));}});
rows.forEach(row=>tbody.appendChild(row));}}));
</script></body></html>'''
    atomic_write(output.with_suffix(".html"), document)
    static_figure(rows, output, timestamp)
    print(json.dumps({"completed_trials": len(rows), "continued_trials": report["continued_trials"],
                      "best_trial": best["trial"], "best_score": best["score"],
                      "html": str(output.with_suffix(".html")), "png": str(output.with_suffix(".png"))}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs", type=Path, nargs="+", default=[ROOT / "logs/job_59199/darkchess",
                                                               ROOT / "logs/darkchess_continuous/darkchess"])
    parser.add_argument("--output", type=Path, default=ROOT / "reports/darkchess_runs")
    parser.add_argument("--watch", type=int, default=0, help="Regenerate every N seconds; 0 means one snapshot")
    args = parser.parse_args()
    if args.watch and args.watch < 10:
        parser.error("--watch must be zero or at least 10 seconds")
    try:
        while True:
            generate(args)
            if not args.watch:
                break
            time.sleep(args.watch)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
