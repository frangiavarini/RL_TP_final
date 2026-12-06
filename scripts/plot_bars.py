"""Barras de resultados finales y test causal (media ± desvío entre semillas).

    python scripts/plot_bars.py runs_grid --out figs/grid_resultados.png --random 0.31

Arriba: éxito y % de celdas revisitadas de A0–A3. Abajo: test causal (éxito de A2 y
A3 con marcas normales, ocultas y aleatorias). Letra grande para que se lea en el
informe; el título va en el caption de LaTeX.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

plt.rcParams.update({
    "font.size": 17, "font.weight": "bold",
    "axes.titlesize": 22, "axes.titleweight": "bold", "axes.labelweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 1.5,
    "xtick.labelsize": 18, "ytick.labelsize": 17,
})

AG = [("A0", "#7f7f7f"), ("A1", "#1f77b4"), ("A2", "#2ca02c"), ("A3", "#d62728")]
CAUSAL = [("A2", "A2 · Marcado automático", "#2ca02c"), ("A3", "A3 · Escritura aprendida", "#d62728")]
VIEWS = [("normal", "Marcas normales", 1.0, None), ("hidden", "Marcas ocultas", 0.55, "//"),
         ("random", "Marcas aleatorias", 0.25, "..")]


def stat(runs: Path, agent: str, view: str, key: str):
    xs = []
    for d in sorted(runs.glob(f"{agent}_*_s*")):
        p = d / "eval" / f"{view}_model" / "summary.json"
        if p.exists():
            xs.append(json.load(open(p))[key]["mean"])
    return (np.mean(xs), np.std(xs)) if xs else (np.nan, 0)


def pct(x: float) -> str:
    return f"{100 * x:.1f}%".replace(".", ",")


def bar(ax, x, m, s, width, **kw):
    ax.bar(x, m, width, **kw)
    ax.errorbar(x, m, yerr=s, color="k", capsize=6, lw=2, capthick=2)
    ax.text(x, m + s + 0.02, pct(m), ha="center", va="bottom", fontsize=20, fontweight="bold")


def setup(ax):
    ax.set_ylim(0, 1.12)
    ax.set_yticks(np.linspace(0, 1, 6))
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--random", type=float, default=None, help="éxito del agente aleatorio (línea punteada)")
    args = ap.parse_args()

    fig = plt.figure(figsize=(14, 10))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.15], hspace=0.35, wspace=0.18)
    top = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])]
    bottom = fig.add_subplot(gs[1, :])

    for ax, key, title in [(top[0], "success", "Éxito"), (top[1], "revisit_frac", "Revisitas")]:
        for i, (a, c) in enumerate(AG):
            m, s = stat(args.runs, a, "normal", key)
            bar(ax, i, m, s, 0.65, color=c)
        ax.set_xticks(range(len(AG)), [a for a, _ in AG])
        ax.set_title(title)
        setup(ax)
    if args.random is not None:
        top[0].axhline(args.random, ls="--", c="k", lw=1.8)

    w = 0.28
    for j, (v, vlab, alpha, hatch) in enumerate(VIEWS):
        for i, (a, _, c) in enumerate(CAUSAL):
            m, s = stat(args.runs, a, v, "success")
            bar(bottom, i + (j - 1) * w, m, s, w, color=c, alpha=alpha, hatch=hatch,
                edgecolor="k", lw=1.5, label=vlab if i == 0 else None)
    bottom.set_xticks([0, 1], [lab for _, lab, _ in CAUSAL])
    bottom.set_title("Éxito al cambiar las marcas que lee el agente")
    setup(bottom)
    if args.random is not None:
        bottom.axhline(args.random, ls="--", c="k", lw=1.8)
    # Leyenda en gris para que no parezca de un solo agente.
    from matplotlib.patches import Patch
    handles = [Patch(facecolor="#2ca02c", alpha=alpha, hatch=hatch, edgecolor="k", label=vlab)
               for _, vlab, alpha, hatch in VIEWS]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=19,
               bbox_to_anchor=(0.5, -0.01))
    fig.subplots_adjust(bottom=0.11, top=0.95, left=0.08, right=0.98)
    fig.savefig(args.out, dpi=200)
    print(f"Listo: {args.out}")


if __name__ == "__main__":
    main()
