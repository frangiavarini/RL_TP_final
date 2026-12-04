"""Verifica integridad de la descarga y consistencia de resultados de una suite."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def audit(root):
    plan = json.loads((root / "plan.json").read_text())
    status = json.loads((root / "status.json").read_text())
    expected = {job["name"] for job in plan["jobs"]}
    assert len(status) == len(expected)
    assert {s["name"] for s in status if s["ok"]} == expected
    n_evals = n_episodes = n_commands = steps = 0
    for job in plan["jobs"]:
        name = job["name"]
        for i, command in enumerate(job["commands"]):
            done = json.loads((root / "jobs" / name / f"{i:02}.done.json").read_text())
            assert done["command"] == command
            n_commands += 1
        model = root / "models" / name / "model.zip"
        digest = hashlib.sha256(model.read_bytes()).hexdigest()
        timing = json.loads((model.parent / "train_time.json").read_text())
        assert timing["actual_steps"] >= job["requested_train_steps"]
        steps += timing["actual_steps"]
        for cmd in job["commands"][1:]:
            condition = Path(cmd[cmd.index("--out") + 1]).name
            folder = root / "eval" / name / condition
            manifest = json.loads((folder / "manifest.json").read_text())
            summary = json.loads((folder / "summary.json").read_text())
            rows = read_rows(folder / "episodes.csv")
            assert manifest["model_sha256"] == digest
            assert len(rows) == summary["n"] == int(cmd[cmd.index("--episodes") + 1])
            assert len({(r["seed"], r["action_seed"]) for r in rows}) == len(rows)
            for key in ("success", "steps", "return_base", "return_shaping", "return_training", "revisit_frac", "write_rate"):
                assert np.isclose(np.mean([float(r[key]) for r in rows]), summary[key])
            for r in rows:
                assert np.isclose(float(r["return_base"]) + float(r["return_shaping"]), float(r["return_training"]))
                assert 1 <= int(r["steps"]) <= manifest["max_steps"]
                assert (r["terminated"] == "True") or (r["truncated"] == "True")
                assert float(r["success"]) == float(r["terminated"] == "True")
            # Todos los pasos deben estar presentes, no solo el resumen final.
            with (folder / "steps.csv").open(encoding="utf-8") as f:
                assert sum(1 for _ in f) - 1 == sum(int(r["steps"]) for r in rows)
            n_evals += 1
            n_episodes += len(rows)
        for size in (3, 4):
            hidden = root / "eval" / name / f"size{size}_hidden" / "episodes.csv"
            no_write = root / "eval" / name / f"size{size}_no_write" / "episodes.csv"
            if hidden.exists() and no_write.exists():
                a, b = read_rows(hidden), read_rows(no_write)
                keys = ("seed", "action_seed", "success", "steps", "revisit_frac", "return_base")
                assert len(a) == len(b)
                assert all(all(x[k] == y[k] for k in keys) for x, y in zip(a, b))
    return dict(stage=plan["stage"], models=len(expected), completed_commands=n_commands,
                evaluations=n_evals, episodes=n_episodes, actual_train_steps=steps,
                model_hashes_match=True, episode_summaries_match=True, step_rows_complete=True,
                hidden_no_write_task_outcomes_match=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    result = audit(args.root)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
