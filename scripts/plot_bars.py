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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--random", type=float, default=None)
    args = ap.parse_args()

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    for ax, key, title in [(axes[0], "success", "Tasa de éxito"), (axes[1], "revisit_frac", "% celdas revisitadas")]:
        for i, (a, lab, c) in enumerate(AG):
            m, s = stat(args.runs, a, "normal", key)
            ax.bar(i, m, yerr=s, color=c, capsize=4)
            ax.text(i, m + s + 0.015, f"{100 * m:.0f} %", ha="center", fontsize=10)
        ax.set_xticks(range(len(AG)), [lab for _, lab, _ in AG], fontsize=9)
        ax.set_title(title)
        ax.set_ylim(0, 1)
        ax.grid(axis="y", alpha=0.3)
    if args.random is not None:
        axes[0].axhline(args.random, ls="--", c="k", lw=0.8)
        axes[0].text(3.45, args.random + 0.01, "azar", ha="right", fontsize=8)

    ax = axes[2]
    w = 0.26
    for j, (v, vlab, alpha) in enumerate(VIEWS):
        for i, (a, _, c) in enumerate(AG[2:]):
            m, s = stat(args.runs, a, v, "success")
            ax.bar(i + (j - 1) * w, m, w, yerr=s, color=c, alpha=alpha, capsize=3,
                   label=vlab if i == 0 else None, edgecolor="k", lw=0.5)
            ax.text(i + (j - 1) * w, m + s + 0.015, f"{100 * m:.0f}", ha="center", fontsize=9)
    ax.set_xticks([0, 1], ["A2 marca fija", "A3 marca aprendida"])
    ax.set_title("Test causal: éxito según lo que ve de las marcas")
    ax.set_ylim(0, 1)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8, loc="upper right")
    if args.random is not None:
        ax.axhline(args.random, ls="--", c="k", lw=0.8)
    fig.suptitle(f"Resultados en 100 laberintos no vistos — media ± desvío entre semillas ({args.runs})")
    fig.tight_layout()
    fig.savefig(args.out, dpi=130)
    print(f"Listo: {args.out}")


if __name__ == "__main__":
    main()
