"""Audita el lote terminado y resume por semilla, sin tratar 600 episodios como independientes."""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

MODES = ("none", "learned", "auto_before", "auto_after")
METRICS = ("success", "steps", "revisit_frac", "cells_visited", "entries", "initial_distance",
           "blocked_fraction", "turn_fraction", "write_rate", "observed_one_rate", "marked_cells")


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("download", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    root = args.download / "runs" / "batch"
    status = json.loads((root / "status.json").read_text())
    assert json.loads((args.download / "exit.json").read_text())["exit_code"] == 0
    assert status["state"] == "complete" and len(status["results"]) == 24
    assert all(r["ok"] and r["returncode"] == 0 for r in status["results"])
    expected = {f"{kind}_{mode}_s{seed}" for kind in ("grid", "miniworld") for mode in MODES for seed in (0, 1, 2)}
    assert {r["name"] for r in status["results"]} == expected
    grouped, episodes, rows, steps, hashes = defaultdict(list), {}, [], 0, {}
    for name in sorted(expected):
        folder = root / "models" / name
        meta = json.loads((folder / "manifest.json").read_text())
        result = json.loads((folder / "result.json").read_text())
        timing = json.loads((folder / "train_time.json").read_text())
        assert result["ok"] and timing["requested_steps"] == 1_000_000
        assert timing["actual_steps"] == result["actual_steps"] == 1_000_448
        assert meta["episodes"] == 200 and meta["horizon"] == 300
        assert meta["source_commit"].startswith("67d8e3a")
        digest = hashlib.sha256((folder / "model.zip").read_bytes()).hexdigest()
        assert digest == result["model_sha256"]
        hashes[name] = digest
        steps += timing["actual_steps"]
        kind, mode, seed = meta["env"], meta["mode"], meta["seed"]
        views = ["normal"] + (["hidden"] if mode != "none" else []) + (["no_write"] if mode == "learned" else [])
        assert result["views"] == views
        for view in views:
            es = read_csv(folder / f"{view}.csv")
            summary = json.loads((folder / f"{view}.json").read_text())
            assert len(es) == summary["episodes"] == 200
            assert [(int(e["maze_seed"]), int(e["action_seed"])) for e in es] == [(8_000_000+i, 9_000_000+i) for i in range(200)]
            assert all(1 <= int(e["steps"]) <= 300 and int(e["success"]) == int(e["terminated"] == "True") for e in es)
            assert all(e["terminated"] == "True" or (e["truncated"] == "True" and int(e["steps"]) == 300) for e in es)
            for metric in METRICS:
                assert np.isclose(np.mean([float(e[metric]) for e in es]), summary[metric])
            if view == "normal" and mode in ("auto_after", "none"):
                assert all(float(e["observed_one_rate"]) == float(mode == "auto_after") for e in es)
            record = dict(env=kind, mode=mode, view=view, train_seed=seed, **summary)
            rows.append(record); grouped[(kind, mode, view)].append(record)
            episodes[(kind, mode, seed, view)] = es
        if mode == "learned":
            a, b = episodes[(kind, mode, seed, "hidden")], episodes[(kind, mode, seed, "no_write")]
            task = ("success", "steps", "entries", "revisit_frac", "blocked_fraction", "turn_fraction", "initial_distance")
            assert all(all(x[k] == y[k] for k in task) for x, y in zip(a, b))
    assert len(rows) == 48
    aggregates = []
    for (kind, mode, view), rs in sorted(grouped.items()):
        rs.sort(key=lambda r: r["train_seed"])
        assert [r["train_seed"] for r in rs] == [0, 1, 2]
        record = dict(env=kind, mode=mode, view=view, seeds=3, episodes_per_seed=200)
        for metric in METRICS:
            vals = [r[metric] for r in rs]
            record[metric + "_mean"] = float(np.mean(vals))
            record[metric + "_sd"] = float(np.std(vals, ddof=1))
        record["success_by_seed"] = [r["success"] for r in rs]
        aggregates.append(record)
    contrasts = []
    for kind in ("grid", "miniworld"):
        pairs = [("none", "normal", mode, "normal") for mode in MODES[1:]]
        pairs += [(mode, "normal", mode, "hidden") for mode in MODES[1:]]
        pairs += [("auto_after", "normal", "auto_before", "normal")]
        for lm, lv, rm, rv in pairs:
            for seed in (0, 1, 2):
                a, b = episodes[(kind, lm, seed, lv)], episodes[(kind, rm, seed, rv)]
                assert all(x["initial_distance"] == y["initial_distance"] for x, y in zip(a, b))
                common = [(x, y) for x, y in zip(a, b) if int(x["success"]) and int(y["success"])]
                contrasts.append(dict(env=kind, left=f"{lm}/{lv}", right=f"{rm}/{rv}", train_seed=seed,
                    success_delta_pp=float(np.mean([int(y["success"])-int(x["success"]) for x, y in zip(a, b)])*100),
                    steps_delta=float(np.mean([int(y["steps"])-int(x["steps"]) for x, y in zip(a, b)])),
                    common_successes=len(common),
                    steps_delta_common_success=float(np.mean([int(y["steps"])-int(x["steps"]) for x, y in common])) if common else None))
    random = {}
    for kind in ("grid", "miniworld"):
        p = root / "random" / kind
        es = read_csv(p / "normal.csv")
        random[kind] = json.loads((p / "normal.json").read_text())
        assert len(es) == 200 and np.isclose(np.mean([int(e["success"]) for e in es]), random[kind]["success"])
        random[kind]["success_within_3_steps"] = sum(int(e["success"]) and int(e["steps"]) <= 3 for e in es)
        random[kind]["initial_distance_zero"] = sum(int(e["initial_distance"]) == 0 for e in es)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, data in (("by_seed", rows), ("aggregates", aggregates), ("paired_contrasts", contrasts)):
        (args.out / f"{name}.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
        with (args.out / f"{name}.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0])); writer.writeheader(); writer.writerows(data)
    (args.out / "random_baselines.json").write_text(json.dumps(random, indent=2), encoding="utf-8")
    integrity = dict(models=24, evaluations=48, evaluation_episodes=9600, random_episodes=400,
                     actual_train_steps=steps, model_sha256=hashes, summaries_match=True,
                     constant_input_controls_match=True, hidden_no_write_task_outcomes_match=True)
    (args.out / "integrity.json").write_text(json.dumps(integrity, indent=2), encoding="utf-8")
    # Cada punto es una semilla entrenada; la línea aleatoria es una política fija.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), constrained_layout=True)
    labels = ["Sin marcas", "Aprendidas", "Auto: previa", "Auto: posterior"]
    for ax, kind in zip(axes, ("grid", "miniworld")):
        for i, mode in enumerate(MODES):
            a = next(r for r in aggregates if (r["env"], r["mode"], r["view"]) == (kind, mode, "normal"))
            ax.bar(i, 100*a["success_mean"], color="#377cab", alpha=.65)
            ax.scatter(i+np.array([-.1, 0, .1]), 100*np.array(a["success_by_seed"]), color="#122737", s=25, zorder=3)
        ax.axhline(100*random[kind]["success"], color="#c46718", ls="--", label="Política aleatoria (200 episodios)")
        ax.set_xticks(range(4), labels, fontsize=9); ax.set_ylim(0, 100)
        ax.set_title("Grilla 9×9" if kind == "grid" else "MiniWorld 3×3 habitaciones")
        ax.set_ylabel("Éxito (%)"); ax.grid(axis="y", alpha=.2); ax.set_axisbelow(True)
        ax.legend(fontsize=8, loc="upper left")
    fig.suptitle("1M pasos por modelo · 3 semillas · 200 episodios por política\nLas barras son medias; los puntos muestran cada semilla")
    fig.savefig(args.out / "success.png", dpi=160); plt.close(fig)
    print("Auditoría completa: 24 modelos, 48 evaluaciones, 9.600 episodios + 400 aleatorios")
    for a in aggregates:
        if a["view"] == "normal":
            print(a["env"], a["mode"], f"{100*a['success_mean']:.2f}% +/- {100*a['success_sd']:.2f} pp", a["success_by_seed"])


if __name__ == "__main__":
    main()
