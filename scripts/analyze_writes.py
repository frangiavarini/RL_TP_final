"""Calcula P(bit > 0 | contexto) por semilla para las evaluaciones de A3."""

import argparse
import csv
from collections import Counter
from pathlib import Path
from statistics import mean, stdev

CONTEXTS = ("Todas", "Primera visita", "Revisita", "Callejón", "Pasillo",
            "Cruce", "Sin marca", "Ya marcada")


def count_actions(path):
    totals = Counter()
    writes = Counter()
    with path.open(newline="") as file:
        for row in csv.DictReader(file):
            openings = int(row["n_open"])
            if openings >= 3:
                geometry = "Cruce"
            elif openings == 2:
                geometry = "Pasillo"
            else:
                geometry = "Callejón"
            visit = "Primera visita" if int(row["visits_to_cell"]) == 1 else "Revisita"
            mark = "Ya marcada" if int(row["already_marked"]) else "Sin marca"
            for context in ("Todas", visit, geometry, mark):
                totals[context] += 1
                writes[context] += int(int(row["value"]) > 0)
    return totals, writes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, help="Directorio con las corridas")
    args = parser.parse_args()

    paths = sorted(args.runs.glob("A3_goal_s*/eval/normal_model/steps.csv"))
    if not paths:
        raise SystemExit(f"No se encontraron evaluaciones normales de A3 en {args.runs}")
    seeds = [path.parents[2].name.rsplit("_s", 1)[1] for path in paths]
    runs = [count_actions(path) for path in paths]

    print("| Contexto | " + " | ".join(f"Semilla {seed}" for seed in seeds)
          + " | Media ± DE |")
    print("|---|" + "---:|" * (len(seeds) + 1))
    for context in CONTEXTS:
        rates = []
        cells = []
        for totals, writes in runs:
            n = totals[context]
            if n:
                rate = 100 * writes[context] / n
                rates.append(rate)
                cells.append(f"{rate:.1f} % ({writes[context]}/{n})")
            else:
                cells.append("—")
        summary = f"{mean(rates):.1f} %" if rates else "—"
        if len(rates) > 1:
            summary = f"{mean(rates):.1f} ± {stdev(rates):.1f} %"
        print(f"| {context} | " + " | ".join(cells) + f" | {summary} |")


if __name__ == "__main__":
    main()
