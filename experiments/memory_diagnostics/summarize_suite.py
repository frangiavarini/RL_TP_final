"""Resume resultados nuevos sin mezclar sensores, shaping ni semillas."""
import argparse
import csv
import json
from pathlib import Path

import yaml


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    rows = []
    for path in sorted((args.root / "eval").glob("*/*/summary.json")):
        model_name, condition = path.parts[-3:-1]
        meta = yaml.safe_load((args.root / "models" / model_name / "run.yaml").read_text(encoding="utf-8"))
        manifest = json.loads((path.parent / "manifest.json").read_text(encoding="utf-8"))
        summary = json.loads(path.read_text(encoding="utf-8"))
        with (path.parent / "episodes.csv").open(newline="", encoding="utf-8") as f:
            episodes = list(csv.DictReader(f))
        marked_fraction = sum(float(e["marked_cells"])/max(float(e["cells_visited"]), 1)
                              for e in episodes) / len(episodes)
        rows.append(dict(model=model_name, condition=condition, agent=meta["agent"],
                         seed=meta["seed"], sensors=meta.get("sensors", "camera"),
                         shaping=meta["env_kwargs"]["shaping"],
                         bit_entropy_weight=meta.get("bit_entropy_weight", 1),
                         train_steps_requested=meta["config"]["total_timesteps"],
                         eval_env_seed=manifest["env_seed"], eval_action_seed=manifest["action_seed"],
                         model_sha256=manifest["model_sha256"], **summary))
        rows[-1]["marked_fraction_episode_mean"] = marked_fraction
    if not rows:
        raise SystemExit("Todavía no hay evaluaciones completas")
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "evaluations.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.out / "evaluations.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"{len(rows)} evaluaciones completas; no se promediaron contratos diferentes.")


if __name__ == "__main__":
    main()
