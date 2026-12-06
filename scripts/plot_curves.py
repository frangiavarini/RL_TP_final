"""Curvas de aprendizaje (media ± desvío entre semillas) desde los logs de TensorBoard.

Uso: python scripts/plot_curves.py runs --out figs
Genera figs/curvas.png (éxito, % revisitadas, pasos en exitosos, tasa de escritura)
y figs/entropia_bit.png (entropía de la cabeza del bit por corrida de A3).
"""
from __future__ import annotations

import argparse
import glob
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter, PercentFormatter
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

# Letra grande para que se lea en el informe; el título general va en el caption de LaTeX.
plt.rcParams.update({
    "font.size": 17, "font.weight": "bold",
    "axes.titlesize": 21, "axes.titleweight": "bold", "axes.labelweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 1.5,
    "xtick.labelsize": 16, "ytick.labelsize": 16, "lines.linewidth": 2.5,
})

METRICS = [("tp/success", "Tasa de éxito"), ("tp/revisit_frac", "% celdas revisitadas"),
           ("tp/steps_success", "Pasos (episodios exitosos)"), ("tp/write_rate", "Tasa de escritura")]
COLORS = {"A0_goal": "#7f7f7f", "A1_goal": "#1f77b4", "A2_goal": "#2ca02c",
          "A3_goal": "#d62728", "A3_none": "#ff7f0e"}
LABELS = {"A0_goal": "A0 sin memoria", "A1_goal": "A1 LSTM", "A2_goal": "A2 marca fija",
          "A3_goal": "A3 marca aprendida", "A3_none": "A3 sin shaping"}


def style(exp: str, all_exps) -> tuple[str, str]:
    """Color y etiqueta. Si todas las corridas usan el mismo shaping (p. ej. la grilla,
    todas *_none), se colorea solo por agente."""
    if len({e.split("_", 1)[1] for e in all_exps}) == 1:
        exp = exp.split("_")[0] + "_goal"
    return COLORS.get(exp), LABELS.get(exp, exp)


def load(run_dir: Path) -> dict:
    files = glob.glob(str(run_dir / "tb" / "**" / "events.out.tfevents.*"), recursive=True)
    ea = EventAccumulator(files[0], size_guidance={"scalars": 0})
    ea.Reload()
    return {t: (np.array([e.step for e in ea.Scalars(t)]), np.array([e.value for e in ea.Scalars(t)]))
            for t in ea.Tags()["scalars"]}


def smooth(y, k=10):
    if len(y) < k:
        return y
    return np.convolve(y, np.ones(k) / k, mode="valid")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", type=Path)
    ap.add_argument("--out", type=Path, default=Path("figs"))
    ap.add_argument("--prefix", default="", help="prefijo de los nombres de archivo (p. ej. grid_)")
    ap.add_argument("--random", type=float, default=0.37, help="éxito del agente aleatorio")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    groups = defaultdict(list)
    for d in sorted(args.runs.iterdir()):
        if (d / "tb").exists():
            groups[d.name.rsplit("_s", 1)[0]].append((d.name, load(d)))

    t_max = max(s[t][0].max() for runs in groups.values() for _, s in runs for t in s if t.startswith("tp/"))
    grid = np.linspace(0, t_max, 200)
    fig, axes = plt.subplots(2, 2, figsize=(14, 10.5))
    for ax, (tag, title) in zip(axes.flat, METRICS):
        for exp, runs in groups.items():
            if tag == "tp/write_rate" and not exp.startswith(("A2", "A3")):
                continue
            ys = []
            for _, s in runs:
                if tag not in s:
                    continue
                x, y = s[tag]
                y = smooth(y)
                x = x[len(x) - len(y):]
                ys.append(np.interp(grid, x, y, left=np.nan, right=np.nan))
            if not ys:
                continue
            ys = np.array(ys)
            m, sd = np.nanmean(ys, 0), np.nanstd(ys, 0)
            c, lab = style(exp, groups)
            ax.plot(grid, m, color=c, label=f"{lab} (n={len(ys)})")
            ax.fill_between(grid, m - sd, m + sd, color=c, alpha=0.15)
        ax.set_title(title)
        if tag in ("tp/success", "tp/revisit_frac", "tp/write_rate"):
            ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1e6:g}M" if v else "0"))
        ax.set_xlabel("pasos de entrenamiento")
        ax.grid(alpha=0.3)
    axes[0, 0].axhline(args.random, ls="--", c="k", lw=1.8,
                       label=f"azar (~{100 * args.random:.0f} %)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=17)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(args.out / f"{args.prefix}curvas.png", dpi=200)

    fig, ax = plt.subplots(figsize=(9, 6.5))
    for exp in ("A3_goal", "A3_none"):
        for i, (name, s) in enumerate(groups.get(exp, [])):
            if "tp/entropy_bit" in s:
                x, y = s["tp/entropy_bit"]
                ax.plot(x, y, color=COLORS[exp], alpha=0.5 + 0.2 * i, lw=2,
                        label=f"{LABELS[exp]}" if i == 0 else None)
    ax.axhline(np.log(2), ls="--", c="k", lw=1.8, label="máximo (ln 2)")
    ax.set_title("Entropía del bit (A3)")
    ax.set_xlabel("pasos de entrenamiento")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1e6:g}M" if v else "0"))
    ax.set_ylim(0, 0.75)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=16, loc="lower left")
    fig.tight_layout()
    fig.savefig(args.out / f"{args.prefix}entropia_bit.png", dpi=200)
    print(f"Listo: {args.out}/{args.prefix}curvas.png, {args.out}/{args.prefix}entropia_bit.png")


if __name__ == "__main__":
    main()
