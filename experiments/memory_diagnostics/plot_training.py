"""Curvas de entrenamiento por corrida, sin confundirlas con evaluación held-out."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    tags = [("tp/success", "Éxito durante entrenamiento"),
            ("tp/entropy_bit", "Entropía del bit (nats)"),
            ("tp/write_rate", "Fracción de acciones que escriben"),
            ("tp/return_base", "Retorno de tarea durante entrenamiento")]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
    rows = []
    for model in sorted(args.models.glob("camera_A3_goal_bit*_s0")):
        files = list(model.glob("tb/**/events.out.tfevents.*"))
        if len(files) != 1:
            raise ValueError(f"Se esperaba un log sin reanudaciones: {model}")
        events = EventAccumulator(str(files[0]), size_guidance={"scalars": 0})
        events.Reload()
        label = "Peso de entropía " + model.name.split("_bit")[1].split("_")[0]
        for ax, (tag, title) in zip(axes.flat, tags):
            values = events.Scalars(tag)
            x = np.array([v.step for v in values])
            y = np.array([v.value for v in values])
            rows.extend(dict(model=model.name, tag=tag, step=int(v.step), value=float(v.value)) for v in values)
            k = min(20, len(y))
            ax.plot(x[k-1:], np.convolve(y, np.ones(k)/k, mode="valid"), label=label)
            ax.set_title(title)
            ax.set_xlabel("Transiciones de entrenamiento")
            ax.grid(alpha=.2)
    axes[0, 0].set_ylim(0, 1.02)
    axes[0, 1].axhline(np.log(2), color="gray", ls="--", lw=1)
    axes[0, 1].set_ylim(0, .72)
    axes[1, 0].set_ylim(0, 1.02)
    axes[1, 1].set_ylim(0, 1.02)
    axes[0, 0].legend()
    fig.suptitle("Una semilla por política; media móvil de 20 registros. No son resultados de test.")
    args.out.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out / "training.png", dpi=160)
    plt.close(fig)
    with (args.out / "training_scalars.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["model", "tag", "step", "value"])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
