"""Control post hoc separado: ocultar historia conservando la marca actual de A2."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

from .compare import paired


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pilot", type=Path)
    ap.add_argument("controls", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    rows, comparisons = [], []
    for folder in sorted(args.controls.glob("*/size*_current_only")):
        name, condition = folder.parts[-2:]
        size = int(condition[4])
        base = args.pilot / "eval" / name
        manifest = json.loads((folder / "manifest.json").read_text())
        model = args.pilot / "models" / name / "model.zip"
        assert hashlib.sha256(model.read_bytes()).hexdigest() == manifest["model_sha256"]
        for view in ("normal", "hidden", "current_only"):
            src = folder if view == "current_only" else base / f"size{size}_{view}"
            data = json.loads((src / "summary.json").read_text())
            rows.append(dict(model=name, size=size, intervention=view, **data))
        comparisons.append(dict(model=name, size=size, contrast="current_only_minus_normal",
                                **paired(base / f"size{size}_normal" / "episodes.csv", folder / "episodes.csv")))
        if name.startswith("pose_marks_"):
            # Sin cámara ni vecinos, A2 solo ve su marca actual constante.
            assert (base / f"size{size}_normal" / "episodes.csv").read_bytes() == (folder / "episodes.csv").read_bytes()
    assert len(comparisons) == 8, "Se esperan cuatro A2 por dos tamaños"
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "comparisons.json").write_text(json.dumps(comparisons, indent=2), encoding="utf-8")
    with (args.out / "evaluations.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("8 controles verificados; pose_marks reproduce normal exactamente en ambos tamaños")
    for r in rows:
        print(r["model"], r["size"], r["intervention"], r["success"], round(r["steps"], 2))


if __name__ == "__main__":
    main()
