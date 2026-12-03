"""Render the six Xing GB10 frontiers. Run beside gb10-throughput.csv."""
import csv
from pathlib import Path
from statistics import mean, median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
CONTEXTS = (2048, 4096, 8192, 16384, 32768, 65536)
APPENDS = (2048, 2048, 4096, 8192, 16384, 32768)
BODIES = (("Q8_0", "#687789"), ("Q4_K", "#087f8c"))


def main():
    with (HERE / "gb10-throughput.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 24
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False,
                         "axes.spines.right": False, "savefig.facecolor": "white"})
    fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
    fig.suptitle("Xing4.1 Preview · R13+8 hVQ", fontsize=18, fontweight="bold", y=0.98)
    fig.text(0.5, 0.93, "One DGX Spark / GB10 · 2K–64K incremental sweep · 2026-12-03",
             ha="center", color="#4b5563")
    x = [n // 1024 for n in CONTEXTS]
    for ax, (field, title) in zip(axes, (("prefill_tps", "Incremental prefill"),
                                         ("gen_tps", "Decode (MTP off)"))):
        for body, color in BODIES:
            runs = []
            for run in ("a", "b"):
                matching = [r for r in rows if (r["body"], r["run"]) == (body, run)]
                assert tuple(int(r["ctx_tokens"]) for r in matching) == CONTEXTS
                assert tuple(int(r["prefill_tokens"]) for r in matching) == APPENDS
                assert all(r["gen_tokens"] == "32" and r["prefill_chunk"] == "8192" for r in matching)
                runs.append([float(r[field]) for r in matching])
            pairs = list(zip(*runs))
            ax.fill_between(x, [min(p) for p in pairs], [max(p) for p in pairs],
                            color=color, alpha=0.17, linewidth=0)
            ax.plot(x, [median(p) for p in pairs], color=color, linewidth=2,
                    label=f"{body} body · {median(map(mean, runs)):,.1f} tok/s")
        ax.set_title(title, loc="left", fontsize=13, pad=10)
        ax.set_ylabel("Tokens / second")
        ax.grid(alpha=0.2)
        ax.margins(y=0.22)
    axes[0].legend(loc="lower left", framealpha=0.92)
    axes[1].legend(loc="center right", framealpha=0.92)
    axes[1].set_xlabel("Context frontier (K = 1,024)")
    axes[1].set_xticks(x)
    axes[1].set_xlim(x[0], x[-1])
    footer = ("Lines show the median at each measured frontier. Shading spans the two fresh runs per body.\n"
              "Each process extended one prompt and generated 32 greedy tokens at each frontier.\n"
              "E4M3 routed experts · 8,192-row prefill chunks · 300–2,200 MHz clocks\n"
              "Legend rates give the median of the two run means across the six frontiers.")
    fig.text(0.5, 0.06, footer, ha="center", va="center", fontsize=9,
             color="#4b5563", linespacing=1.6)
    fig.subplots_adjust(top=0.87, bottom=0.17, left=0.1, right=0.97, hspace=0.3)
    fig.savefig(HERE / "gb10-throughput.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
