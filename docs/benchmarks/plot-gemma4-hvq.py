#!/usr/bin/env python3
"""Render recorded Gemma-4 hVQ sweeps in the model-card style.

usage: plot-gemma4-hvq.py [DATA_DIR]

DATA_DIR (default: the 2026-11-29 record) holds one CSV per fresh process,
`run-N.csv`, laid out by the campaign that produced it. Each row is one
frontier measured with its whole prompt (no prefix reuse). An optional
`plot.json` there overrides the title, subtitle, hardware line, x ticks and
footer. Requires matplotlib.
"""
import csv
import json
import math
import sys
from pathlib import Path
from statistics import mean, median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


HERE = Path(__file__).parent
DATA = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "gemma4-hvq-4070-16k-2026-11-29"
GENERATED = 128
VARIANTS = (("base", "Before", "#687789"), ("run", "hVQ + MTP", "#087f8c"), ("final", "After", "#087f8c"))
METRICS = (
    ("prefill_tps", "Full prompt prefill"),
    ("gen_tps", "Decode (MTP draft 2)"),
)
DEFAULTS = {
    "title": "Gemma-4 26B A4B · hVQ + MTP",
    "subtitle": "One RTX 4070 SUPER 12 GiB · 2K–16K full-prefill · 2026-11-29",
    "heading": "Gemma-4 26B A4B hVQ: 2K–16K throughput",
    "hardware": "one NVIDIA GeForce RTX 4070 SUPER 12 GiB, SM clocks unpinned",
    "labels": {},
    "xticks": [2, 4, 6, 8, 10, 12, 14, 16],
    "footer": [
        "Curves: per-frontier medians; bands: min–max of 3 fresh processes; legend: median of run means.",
        "Full prompt prefill + 128 greedy tokens · zero KV reuse · one process per frontier",
        "No --ssd-streaming flag · 4 GiB expert cache · MTP draft 2 · Q8_0 dense-down tile 32",
        "Gemma-4 26B A4B hVQ · JLFN/ds4-dfm-rs gemma4-hvq (834d4136)",
    ],
}


def settings():
    path = DATA / "plot.json"
    custom = json.loads(path.read_text()) if path.exists() else {}
    return {**DEFAULTS, **custom}


def load_runs(prefix):
    runs = []
    for path in sorted(DATA.glob(f"{prefix}-*.csv"), key=lambda p: int(p.stem.split("-")[-1])):
        with path.open() as source:
            rows = list(csv.DictReader(source))
        assert rows, path
        # One process per frontier, so every row prefills its whole prompt.
        assert all(int(row["prefill_tokens"]) == int(row["ctx_tokens"]) for row in rows), path
        assert all(0 < int(row["gen_tokens"]) <= GENERATED for row in rows), path
        for key, _ in METRICS:
            assert all(math.isfinite(float(row[key])) and float(row[key]) > 0 for row in rows), path
        runs.append(rows)
    frontiers = [int(row["ctx_tokens"]) for row in runs[0]] if runs else []
    assert all([int(row["ctx_tokens"]) for row in run] == frontiers for run in runs), prefix
    return runs, frontiers


def summarize(runs, frontiers):
    report = {"repeats": len(runs), "frontiers": [], "metrics": {}}
    for key, _ in METRICS:
        run_means = [mean(float(row[key]) for row in run) for run in runs]
        report["metrics"][key] = {
            "run_means": run_means,
            "median_run_mean": median(run_means),
        }
    for index, frontier in enumerate(frontiers):
        row = {"frontier_tokens": frontier,
               "actual_prompt_tokens": int(runs[0][index]["prefill_tokens"]),
               "generated_tokens": int(runs[0][index]["gen_tokens"])}
        for key, _ in METRICS:
            values = [float(run[index][key]) for run in runs]
            row[key] = {"runs": values, "median": median(values),
                        "min": min(values), "max": max(values)}
        report["frontiers"].append(row)
    return report


def write_tables(reports, frontiers, config):
    single = list(reports) == ["run"] and reports["run"]["repeats"] == 3
    processes = "Three fresh processes" if single else "Fresh processes per variant"
    full = all(row["generated_tokens"] == GENERATED for report in reports.values() for row in report["frontiers"])
    generated = f"{GENERATED} generated tokens" if full else f"at most {GENERATED} generated tokens"
    lines = [f"# {config['heading']}", "",
             f"Tokens/second on {config['hardware']}.",
             f"{processes}; all samples retained. Each request has",
             f"zero reused tokens and {generated}. Every frontier is a fresh",
             "process with its whole prompt; the input column is the token count.", "",
             "[Conditions and evidence](README.md).", ""]
    for name, report in reports.items():
        label = config["labels"].get(name)
        for key, heading in METRICS:
            runs = report["repeats"]
            header = " | ".join(f"Run {i + 1}" for i in range(runs))
            lines.extend([f"## {heading}{f' · {label}' if label else ''}", "",
                          f"| Frontier | Input tokens | {header} | Median | Min–max |",
                          "|---:|---:|" + "---:|" * (runs + 2)])
            for row in report["frontiers"]:
                value = row[key]
                samples = " | ".join(f"{sample:,.1f}" for sample in value["runs"])
                lines.append(f"| {row['frontier_tokens'] // 1024}K | {row['actual_prompt_tokens']:,} | "
                             f"{samples} | **{value['median']:,.1f}** | "
                             f"{value['min']:,.1f}–{value['max']:,.1f} |")
            summary = report["metrics"][key]
            count = "three run means" if runs == 3 else f"{runs} run mean{'s' if runs > 1 else ''}"
            lines.extend(["", f"Median of the {count}: **{summary['median_run_mean']:,.2f} tok/s**.", ""])
    (DATA / "tables.md").write_text("\n".join(lines))


def plot(reports, frontiers, config):
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False,
                         "axes.spines.right": False, "savefig.facecolor": "white"})
    fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
    fig.suptitle(config["title"], fontsize=18, fontweight="bold", y=0.98)
    fig.text(0.5, 0.93, config["subtitle"], ha="center", color="#4b5563")
    x = [frontier / 1024 for frontier in frontiers]
    for ax, (key, heading) in zip(axes, METRICS):
        for name, default_label, color in VARIANTS:
            report = reports.get(name)
            if not report:
                continue
            values = [row[key] for row in report["frontiers"]]
            center = report["metrics"][key]["median_run_mean"]
            label = config["labels"].get(name, default_label)
            if report["repeats"] > 1:
                ax.fill_between(x, [row["min"] for row in values], [row["max"] for row in values],
                                color=color, alpha=0.17, linewidth=0)
            ax.plot(x, [row["median"] for row in values], color=color, linewidth=2,
                    label=f"{label} · {center:,.1f} tok/s")
            # The record's headline is the top rate of each panel.
            if report["repeats"] > 1 and len(values) > 1:
                best = max(range(len(values)), key=lambda i: values[i]["median"])
                ha = "right" if best == len(values) - 1 else ("left" if best == 0 else "center")
                dx = -6 if ha == "right" else (6 if ha == "left" else 0)
                ax.plot([x[best]], [values[best]["median"]], marker="o", color=color, markersize=5)
                ax.annotate(f"{values[best]['median']:,.1f} at {frontiers[best] // 1024}K",
                            (x[best], values[best]["median"]), textcoords="offset points",
                            xytext=(dx, 10), ha=ha, fontsize=9, color=color)
        ax.set_title(heading, loc="left", fontsize=13, pad=10)
        ax.set_ylabel("Tokens / second")
        ax.grid(alpha=0.2)
        ax.legend(loc="lower right", framealpha=0.92)
        ax.margins(y=0.2)
    axes[-1].set_xlabel("Context frontier (K = 1,024)")
    axes[-1].set_xticks(config["xticks"])
    axes[-1].set_xlim(frontiers[0] / 1024, frontiers[-1] / 1024)
    fig.text(0.5, 0.06, "\n".join(config["footer"]),
             ha="center", va="center", fontsize=9, color="#4b5563", linespacing=1.6)
    fig.subplots_adjust(top=0.87, bottom=0.17, left=0.1, right=0.97, hspace=0.3)
    fig.savefig(DATA / "throughput.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    config = settings()
    reports = {}
    frontiers = []
    for name, _, _ in VARIANTS:
        runs, found = load_runs(name)
        if runs:
            frontiers = frontiers or found
            reports[name] = summarize(runs, found)
    assert reports, f"no run-N.csv, base-N.csv or final-N.csv under {DATA}"
    summary = reports["run"] if list(reports) == ["run"] else reports
    (DATA / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    write_tables(reports, frontiers, config)
    plot(reports, frontiers, config)
    print(json.dumps({name: report["metrics"] for name, report in reports.items()}, indent=2))
