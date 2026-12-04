"""Figura de la réplica histórica; cada punto es una semilla de entrenamiento."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("analysis", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    data = json.loads(args.analysis.read_text(encoding="utf-8"))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    normal = {r["run"]: r for r in data["runs"]}
    for agent, color, shift in [("A2", "#2376ad", -.08), ("A3", "#d47a16", .08)]:
        for i, row in enumerate(r for r in data["paired_interventions"] if r["run"].startswith(agent) and r["intervention"] == "hidden"):
            base = normal[row["run"]]["success"]
            axes[0].plot([shift, 1+shift], [100*base, 100*(base+row["delta_success"])],
                         "o-", color=color, alpha=.65, label=agent if i == 0 else None)
    axes[0].set_xticks([0, 1], ["Marcas normales", "Marcas ocultas"])
    axes[0].set_ylabel("Éxito (%)")
    axes[0].set_ylim(80, 101)
    axes[0].legend()
    contexts = ["first_visit", "revisited", "unmarked", "already_marked"]
    labels = ["Primera visita", "Revisitada", "Sin marca", "Ya marcada"]
    for i, row in enumerate(r for r in data["runs"] if r["run"].startswith("A3")):
        values = [100*row["write_context"][c]["write_fraction_episode_mean"] for c in contexts]
        axes[1].plot(range(4), values, "o-", label=f"Semilla {i}")
    axes[1].set_xticks(range(4), labels, rotation=20)
    axes[1].set_ylabel("Escritura por contexto (%)\nmedia entre episodios con ese contexto")
    axes[1].set_ylim(0, 55)
    axes[1].legend()
    for ax in axes:
        ax.grid(alpha=.2)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
