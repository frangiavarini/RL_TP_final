"""Análisis reproducible de CSV existentes, sin instalar un entorno RL."""
import argparse
import csv
import json
import statistics
from pathlib import Path


def mean(values):
    return statistics.mean(values) if values else None


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_context(rows, predicate):
    selected = [r for r in rows if predicate(r)]
    by_episode = {}
    for r in selected:
        by_episode.setdefault(r["episode"], []).append(int(r["value"]) > 0)
    return {"steps": len(selected), "episodes": len(by_episode),
            "write_fraction_steps": mean([int(r["value"]) > 0 for r in selected]),
            "write_fraction_episode_mean": mean([mean(v) for v in by_episode.values()])}


def analyze(root):
    output = {"source": str(root), "runs": [], "paired_interventions": [],
              "caveats": [
                  "Los CSV históricos fijan semillas del ambiente, no el RNG de acciones.",
                  "Comparaciones pareadas por laberinto; no son trayectorias idénticas.",
                  "No se agrupan pasos como observaciones estadísticas independientes.",
                  "n_open cuenta vecinos de celdas, no bifurcaciones de habitaciones.",
                  "El promedio de pasos exitosos condiciona en conjuntos que pueden cambiar."]}
    for run in sorted(root.iterdir()):
        base = run / "eval" / "normal_model" / "episodes.csv"
        if not base.exists():
            continue
        episodes = read_rows(base)
        success = [r for r in episodes if float(r["success"])]
        record = {"run": run.name, "episodes": len(episodes),
                  "success": mean([float(r["success"]) for r in episodes]),
                  "steps_all": mean([float(r["steps"]) for r in episodes]),
                  "steps_success": mean([float(r["steps"]) for r in success]),
                  "revisit_frac": mean([float(r["revisit_frac"]) for r in episodes]),
                  "write_rate_episode_mean": mean([float(r["write_rate"]) for r in episodes])}
        if run.name.startswith("A3"):
            steps = read_rows(base.parent / "steps.csv")
            record["write_context"] = {
                "first_visit": write_context(steps, lambda r: int(r["visits_to_cell"]) == 1),
                "revisited": write_context(steps, lambda r: int(r["visits_to_cell"]) > 1),
                "unmarked": write_context(steps, lambda r: int(r["already_marked"]) == 0),
                "already_marked": write_context(steps, lambda r: int(r["already_marked"]) > 0),
            }
        output["runs"].append(record)
        normal = {r["seed"]: r for r in episodes}
        for view in ("hidden", "random"):
            file = run / "eval" / f"{view}_model" / "episodes.csv"
            if not file.exists():
                continue
            altered = {r["seed"]: r for r in read_rows(file)}
            if normal.keys() != altered.keys():
                raise ValueError(f"Semillas desparejadas: {file}")
            shared = [k for k in normal if float(normal[k]["success"]) and float(altered[k]["success"])]
            output["paired_interventions"].append({
                "run": run.name, "intervention": view, "n": len(normal),
                "delta_success": mean([float(altered[k]["success"]) - float(normal[k]["success"]) for k in normal]),
                "delta_steps_all": mean([float(altered[k]["steps"]) - float(normal[k]["steps"]) for k in normal]),
                "delta_revisit": mean([float(altered[k]["revisit_frac"]) - float(normal[k]["revisit_frac"]) for k in normal]),
                "n_shared_success": len(shared),
                "delta_steps_shared_success": mean([float(altered[k]["steps"]) - float(normal[k]["steps"]) for k in shared]),
            })
    return output


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    result = analyze(args.root)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "analysis.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    for name, rows in [("runs", result["runs"]), ("paired_interventions", result["paired_interventions"])]:
        flat = [{k: v for k, v in r.items() if not isinstance(v, dict)} for r in rows]
        if flat:
            with (args.out / f"{name}.csv").open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(flat[0]))
                writer.writeheader()
                writer.writerows(flat)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
