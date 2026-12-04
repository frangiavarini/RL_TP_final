"""Todos los resultados normales del piloto, sin seleccionar la mejor corrida."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("evaluations", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    data = json.loads(args.evaluations.read_text(encoding="utf-8"))
    normals = [r for r in data if r["condition"].endswith("_normal")]
    models = sorted({r["model"] for r in normals})
    records = {(r["model"], r["condition"]): r for r in normals}
    fig, axes = plt.subplots(1, 2, figsize=(12, 6.5), constrained_layout=True)
    for ax, camera in zip(axes, [True, False]):
        names = [m for m in models if m.startswith("camera_") == camera]
        labels = []
        for name in names:
            row = next(r for r in normals if r["model"] == name)
            prefix = "" if camera else ("posición" if row["sensors"] == "pose_marks" else "vecindad") + " · "
            label = f"{prefix}{row['agent']} · {row['shaping']}"
            if row["bit_entropy_weight"] != 1:
                label += f" · H(bit) ×{row['bit_entropy_weight']}"
            labels.append(label)
        y = np.arange(len(names))
        for size, offset, color in [(3, -.18, "#2778ad"), (4, .18, "#d47a16")]:
            values = [100*records[(name, f"size{size}_normal")]["success"]
                      if (name, f"size{size}_normal") in records else np.nan for name in names]
            ax.barh(y+offset, values, height=.33, color=color, label=f"{size}×{size} habitaciones")
            for yy, v in zip(y+offset, values):
                if np.isfinite(v):
                    ax.text(v+1, yy, f"{v:.0f}", va="center", fontsize=8)
        ax.set_yticks(y, labels, fontsize=9)
        ax.invert_yaxis()
        ax.set_xlim(0, 108)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_xlabel("Éxito (%)")
        ax.set_title("Con cámara" if camera else "Sin cámara")
        ax.grid(axis="x", alpha=.2)
        ax.set_axisbelow(True)
        ax.legend(loc="lower right", fontsize=8)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
