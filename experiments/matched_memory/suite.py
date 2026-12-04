"""Lote autónomo: pruebas cortas, random y 24 entrenamientos, sin búsquedas abiertas."""
import argparse
import concurrent.futures
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

from .envs import MODES
from .run import write_json


def plan(root):
    return [dict(env=kind, mode=mode, seed=seed, steps=1_000_000,
                 out=str(root / "models" / f"{kind}_{mode}_s{seed}"))
            for kind in ("grid", "miniworld") for seed in (0, 1, 2) for mode in MODES]


def execute(job, root, episodes=200):
    name = Path(job["out"]).name
    command = [sys.executable, "-m", "experiments.matched_memory.run"]
    for key, value in job.items():
        command.extend([f"--{key}", str(value)])
    command.extend(["--episodes", str(episodes)])
    with (root / f"{name}.log").open("w", encoding="utf-8") as log:
        result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
    record = dict(name=name, command=command, ok=result.returncode == 0, returncode=result.returncode)
    write_json(root / f"{name}.done.json", record)
    return record


def summarize(root):
    rows = []
    for result in sorted((root / "models").glob("*/result.json")):
        meta = json.loads((result.parent / "manifest.json").read_text())
        for view in json.loads(result.read_text())["views"]:
            summary = json.loads((result.parent / f"{view}.json").read_text())
            rows.append(dict(env=meta["env"], mode=meta["mode"], train_seed=meta["seed"], view=view, **summary))
    if rows:
        with (root / "summary.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        write_json(root / "summary.json", rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--execute", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    if not 1 <= args.workers <= 4:
        ap.error("workers entre 1 y 4")
    args.out.mkdir(parents=True, exist_ok=False)
    jobs = plan(args.out)
    write_json(args.out / "plan.json", dict(jobs=jobs, requested_steps=24_000_000, episodes_per_eval=200,
               training_seeds=[0, 1, 2], workers=args.workers))
    if not args.execute:
        print("24 entrenamientos x 1M; 48 evaluaciones x 200; dos baselines aleatorios; límite externo obligatorio")
        return
    started = time.monotonic()
    # Validar guardado/carga y estimar ambos entornos antes del lote completo.
    benchmarks = []
    for kind in ("grid", "miniworld"):
        job = dict(env=kind, mode="learned", seed=99, steps=16384, out=str(args.out / "smoke" / kind))
        result = execute(job, args.out, episodes=5)
        if not result["ok"]:
            write_json(args.out / "status.json", dict(state="smoke_failed", results=[result]))
            raise SystemExit(1)
        benchmarks.append(json.loads((Path(job["out"]) / "train_time.json").read_text()))
    # Margen conservador: 24 jobs, cuatro workers, contención x2 + evaluación.
    estimate = sum(12_000_000/b["fps"] for b in benchmarks)/args.workers*2 + 1800
    write_json(args.out / "estimate.json", dict(estimated_seconds=estimate, benchmarks=benchmarks))
    if estimate > 12600:
        write_json(args.out / "status.json", dict(state="budget_guard_stopped", estimated_seconds=estimate))
        raise SystemExit(2)
    for kind in ("grid", "miniworld"):
        cmd = [sys.executable, "-m", "experiments.matched_memory.run", "--env", kind, "--mode", "none",
               "--random", "--episodes", "200", "--out", str(args.out / "random" / kind)]
        subprocess.run(cmd, check=True)
    results = []
    # Completar grilla antes de MiniWorld, sin mezclar presupuestos por condición.
    for kind in ("grid", "miniworld"):
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(execute, job, args.out) for job in jobs if job["env"] == kind]
            for future in concurrent.futures.as_completed(futures):
                result = future.result(); results.append(result)
                write_json(args.out / "status.json", dict(state="running", results=results,
                                                         seconds=time.monotonic()-started))
                summarize(args.out)
                print(json.dumps(result), flush=True)
    good = len(results) == 24 and all(r["ok"] for r in results)
    write_json(args.out / "status.json", dict(state="complete" if good else "failed", results=results,
                                             seconds=time.monotonic()-started))
    raise SystemExit(0 if good else 1)


if __name__ == "__main__":
    main()
