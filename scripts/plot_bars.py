"""Barras de resultados finales y test causal (media ± desvío entre semillas).

    python scripts/plot_bars.py runs_grid --out figs/grid_resultados.png --random 0.31
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

AG = [("A0", "A0\nsin memoria", "#7f7f7f"), ("A1", "A1\nLSTM", "#1f77b4"),
      ("A2", "A2\nmarca fija", "#2ca02c"), ("A3", "A3\nmarca aprendida", "#d62728")]
VIEWS = [("normal", "marcas normales", 1.0), ("hidden", "marcas ocultas", 0.55), ("random", "marcas aleatorias", 0.25)]


def stat(runs: Path, agent: str, view: str, key: str):
    xs = []
    for d in sorted(runs.glob(f"{agent}_*_s*")):
        p = d / "eval" / f"{view}_model" / "summary.json"
        if p.exists():
            xs.append(json.load(open(p))[key]["mean"])
    return (np.mean(xs), np.std(xs)) if xs else (np.nan, 0)


def reported_stats(path):
    """Carga las medias y desvíos publicados cuando faltan los archivos por semilla."""
    results = {}
    environment = None
    views = {"—": "normal", "normales": "normal", "ocultas": "hidden",
             "aleatorias": "random"}
    for line in path.read_text().splitlines():
        if line.startswith("## Grilla 2D"):
            environment = "grid"
        elif line.startswith("## MiniWorld"):
            environment = "noimg"
        if environment is None or not line.startswith("| A"):
            continue
        agent, view, success, _, revisits, _ = (
            field.strip().strip("*") for field in line.strip("|").split("|")
        )
        for metric, value in (("success", success), ("revisit_frac", revisits)):
            results[environment, agent, views[view], metric] = tuple(
                float(number) for number in value.split("±")
            )
    return results


def panel(ax, title):
    ax.set_title(title, fontweight="bold", pad=10)
    ax.set_ylim(0, 1.12)
    ax.set_yticks(np.linspace(0, 1, 6), labels=[f"{x:.0%}" for x in np.linspace(0, 1, 6)])
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.22)
    ax.spines[["top", "right"]].set_visible(False)
    for tick in ax.get_xticklabels() + ax.get_yticklabels():
        tick.set_fontweight("bold")


def label(ax, x, mean, spread):
    percentage = f"{100 * mean:.1f}".replace(".", ",")
    ax.text(x, mean + spread + 0.028, f"{percentage}%",
            ha="center", fontsize=14, fontweight="bold")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", type=Path, nargs="?")
    ap.add_argument("--report", type=Path, help="Tabla publicada de resultados sin imagen")
    ap.add_argument("--environment", choices=("grid", "noimg"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--random", type=float, default=None)
    args = ap.parse_args()
    if args.report and args.environment and args.runs is None:
        reported = reported_stats(args.report)

        def estimate(agent, view, key):
            return reported[args.environment, agent, view, key]

    elif args.runs and args.report is None and args.environment is None:

        def estimate(agent, view, key):
            return stat(args.runs, agent, view, key)

    else:
        ap.error("Indicá el directorio de corridas o --report con --environment.")

    with plt.rc_context({"font.size": 13, "axes.titlesize": 15}):
        fig = plt.figure(figsize=(9, 6.4), layout="constrained")
        grid = fig.add_gridspec(2, 2, height_ratios=[1, 1.1])
        success = fig.add_subplot(grid[0, 0])
        revisits = fig.add_subplot(grid[0, 1])
        ablation = fig.add_subplot(grid[1, :])
        for ax, key, title in [(success, "success", "Éxito"),
                               (revisits, "revisit_frac", "Revisitas")]:
            for i, (agent, _, color) in enumerate(AG):
                m, s = estimate(agent, "normal", key)
                ax.bar(i, m, yerr=s, color=color, capsize=4, width=0.66)
                label(ax, i, m, s)
            ax.set_xticks(range(len(AG)), [agent for agent, _, _ in AG])
            panel(ax, title)
        if args.random is not None:
            success.axhline(args.random, ls="--", c="#252525", lw=1.1)
            ablation.axhline(args.random, ls="--", c="#252525", lw=1.1)

        width = 0.22
        patterns = ("", "//", "..")
        for j, (view, name, opacity) in enumerate(VIEWS):
            for i, (agent, _, color) in enumerate(AG[2:]):
                m, s = estimate(agent, view, "success")
                x = i + (j - 1) * width
                ablation.bar(x, m, width, yerr=s, color=color, alpha=opacity,
                             capsize=3, edgecolor="#252525", hatch=patterns[j],
                             label=name.capitalize() if i == 0 else None)
                label(ablation, x, m, s)
        ablation.set_xticks([0, 1], ["A2 · Marcado automático", "A3 · Escritura aprendida"])
        panel(ablation, "Éxito al cambiar las marcas que lee el agente")
        ablation.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15),
                        ncols=3, frameon=False, prop={"size": 11, "weight": "bold"})
        args.out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.out, dpi=240)
        plt.close(fig)
    print(f"Listo: {args.out}")


if __name__ == "__main__":
    main()
