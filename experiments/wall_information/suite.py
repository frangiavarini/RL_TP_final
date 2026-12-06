"""24 corridas: cuatro memorias x paredes sí/no x tres semillas; un presupuesto fijo."""
import argparse
import concurrent.futures
import csv
import json
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
import numpy as np

from experiments.matched_memory.envs import MODES
from experiments.matched_memory.run import write_json


def plan(root):
    return [dict(env="grid", walls=walls, mode=mode, seed=seed, steps=1_000_000,
                 out=str(root/"models"/f"{walls}_{mode}_s{seed}"))
            for seed in (0, 1, 2) for mode in MODES for walls in ("blind", "local")]


def execute(job, root, episodes=200):
    name = Path(job["out"]).name
    command = [sys.executable, "-m", "experiments.matched_memory.run"]
    for key, value in job.items():
        command.extend([f"--{key}", str(value)])
    command.extend(["--episodes", str(episodes), "--env-seed", "10000000", "--action-seed", "11000000"])
    with (root/f"{name}.log").open("w", encoding="utf-8") as log:
        result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
    record = dict(name=name, command=command, ok=result.returncode == 0, returncode=result.returncode)
    write_json(root/f"{name}.done.json", record)
    return record


def summarize(root):
    rows = []
    for path in sorted((root/"models").glob("*/result.json")):
        meta = json.loads((path.parent/"manifest.json").read_text())
        for view in json.loads(path.read_text())["views"]:
            s = json.loads((path.parent/f"{view}.json").read_text())
            rows.append(dict(walls=meta["walls"], mode=meta["mode"], train_seed=meta["seed"], view=view, **s))
    if rows:
        tmp = root/"summary.tmp"
        with tmp.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        tmp.replace(root/"summary.csv")
        write_json(root/"summary.json", rows)
        groups = defaultdict(list)
        for row in rows:
            groups[(row["walls"], row["mode"], row["view"])].append(row)
        aggregates = []
        for (walls, mode, view), members in sorted(groups.items()):
            if len(members) != 3:
                continue
            aggregates.append(dict(walls=walls, mode=mode, view=view, training_seeds=3,
                success_mean=float(np.mean([r["success"] for r in members])),
                success_sd=float(np.std([r["success"] for r in members], ddof=1)),
                steps_mean=float(np.mean([r["steps"] for r in members])),
                revisit_frac_mean=float(np.mean([r["revisit_frac"] for r in members])),
                blocked_fraction_mean=float(np.mean([r["blocked_fraction"] for r in members]))))
        write_json(root/"aggregates.json", aggregates)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--execute", action="store_true")
    args = ap.parse_args()
    if not 1 <= args.workers <= 4:
        ap.error("workers entre 1 y 4")
    args.out.mkdir(parents=True, exist_ok=False)
    jobs = plan(args.out)
    write_json(args.out/"plan.json", dict(jobs=jobs, requested_steps=24_000_000, workers=args.workers,
                                        eval_episodes=200, env_seed=10000000, action_seed=11000000))
    if not args.execute:
        print("24 modelos x 1M; 48 evaluaciones x 200; 2 baselines aleatorios")
        return
    start = time.monotonic()
    bench = []
    for walls in ("blind", "local"):
        job = dict(env="grid", walls=walls, mode="learned", seed=99, steps=16384,
                   out=str(args.out/"smoke"/walls))
        result = execute(job, args.out, episodes=5)
        if not result["ok"]:
            write_json(args.out/"status.json", dict(state="smoke_failed", results=[result]))
            raise SystemExit(1)
        bench.append(json.loads((Path(job["out"])/"train_time.json").read_text()))
    estimate = sum(12_000_000/b["fps"] for b in bench)/args.workers*2 + 1200
    write_json(args.out/"estimate.json", dict(estimated_seconds=estimate, benchmarks=bench))
    if estimate > 6000:
        write_json(args.out/"status.json", dict(state="budget_guard_stopped", estimated_seconds=estimate))
        raise SystemExit(2)
    for legal in (False, True):
        cmd = [sys.executable, "-m", "experiments.matched_memory.run", "--env", "grid", "--mode", "none",
               "--walls", "local" if legal else "blind", "--random", "--episodes", "200",
               "--env-seed", "10000000", "--action-seed", "11000000", "--out",
               str(args.out/"random"/("legal" if legal else "uniform"))]
        if legal:
            cmd.append("--legal-random")
        subprocess.run(cmd, check=True)
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(execute, job, args.out) for job in jobs]
        for future in concurrent.futures.as_completed(futures):
            result = future.result(); results.append(result)
            write_json(args.out/"status.json", dict(state="running", results=results, seconds=time.monotonic()-start))
            summarize(args.out)
            print(json.dumps(result), flush=True)
    ok = len(results) == 24 and all(r["ok"] for r in results)
    write_json(args.out/"status.json", dict(state="complete" if ok else "failed", results=results, seconds=time.monotonic()-start))
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
