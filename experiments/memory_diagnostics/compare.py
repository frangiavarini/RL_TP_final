"""Contrastes pareados de evaluaciones nuevas, separados por semilla entrenada."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import yaml


def paired(left, right):
    """right - left. IC de laberintos para DOS POLÍTICAS FIJAS, no de entrenamiento."""
    def read(path):
        with path.open(newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        keys = [(int(r["seed"]), int(r["action_seed"])) for r in rows]
        if len(keys) != len(set(keys)):
            raise ValueError(f"Semillas repetidas: {path}")
        return dict(zip(keys, rows))
    a, b = read(left), read(right)
    if a.keys() != b.keys() or not a:
        raise ValueError("El contraste necesita el mismo conjunto no vacío de semillas")
    keys = sorted(a)
    rng = np.random.default_rng(20261203)
    indices = rng.integers(len(keys), size=(2000, len(keys)))
    result = {"n": len(keys), "delta_direction": "right_minus_left",
              "success_gained": sum(float(b[k]["success"]) > float(a[k]["success"]) for k in keys),
              "success_lost": sum(float(b[k]["success"]) < float(a[k]["success"]) for k in keys)}
    for metric in ("success", "steps", "revisit_frac", "return_base"):
        delta = np.array([float(b[k][metric]) - float(a[k][metric]) for k in keys])
        interval = np.quantile(delta[indices].mean(axis=1), [.025, .975])
        result[metric] = {"mean_delta": float(delta.mean()), "paired_bootstrap_95": interval.tolist()}
    common = [k for k in keys if float(a[k]["success"]) and float(b[k]["success"])]
    result["steps_common_success"] = {"n": len(common), "mean_delta": None,
                                      "paired_bootstrap_95": None}
    if common:
        delta = np.array([float(b[k]["steps"]) - float(a[k]["steps"]) for k in common])
        draws = rng.integers(len(common), size=(2000, len(common)))
        result["steps_common_success"].update(
            mean_delta=float(delta.mean()),
            paired_bootstrap_95=np.quantile(delta[draws].mean(axis=1), [.025, .975]).tolist())
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    metadata = {}
    for folder in (args.root / "models").iterdir():
        if (folder / "run.yaml").exists():
            metadata[folder.name] = yaml.safe_load((folder / "run.yaml").read_text(encoding="utf-8"))
    index = {(m["sensors"], m["agent"], m["env_kwargs"]["shaping"], m["bit_entropy_weight"], m["seed"]): name
             for name, m in metadata.items()}
    comparisons = []
    for name, meta in sorted(metadata.items()):
        for size in (3, 4):
            normal = args.root / "eval" / name / f"size{size}_normal" / "episodes.csv"
            if not normal.exists():
                continue
            targets = [(f"intervention:{view}", name, f"size{size}_{view}")
                       for view in ("hidden", "random", "no_write", "current_only")]
            key = (meta["sensors"], meta["agent"], meta["env_kwargs"]["shaping"], meta["bit_entropy_weight"], meta["seed"])
            s, a, shaping, weight, seed = key
            if a == "A2" and (s, "A3", shaping, weight, seed) in index:
                targets.append(("A3_minus_A2", index[(s, "A3", shaping, weight, seed)], f"size{size}_normal"))
            if a == "A3" and weight == 1 and (s, a, shaping, 3, seed) in index:
                targets.append(("bit_entropy_3_minus_1", index[(s, a, shaping, 3, seed)], f"size{size}_normal"))
            if shaping == "goal" and (s, a, "none", weight, seed) in index:
                targets.append(("none_minus_goal", index[(s, a, "none", weight, seed)], f"size{size}_normal"))
            for label, target_name, condition in targets:
                other = args.root / "eval" / target_name / condition / "episodes.csv"
                if other.exists():
                    comparisons.append(dict(contrast=label, size=size, left=name,
                                            right=f"{target_name}/{condition}",
                                            training_seed=seed, **paired(normal, other)))
    args.out.mkdir(parents=True, exist_ok=True)
    payload = {"warning": "IC exploratorios sobre laberintos para políticas fijas. No cuantifican variabilidad entre entrenamientos ni corrigen comparaciones múltiples.",
               "comparisons": comparisons}
    (args.out / "comparisons.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{len(comparisons)} contrastes pareados")


if __name__ == "__main__":
    main()
