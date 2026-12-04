"""Planes finitos: piloto, confirmación de 3 semillas o generalización histórica.

Sin --execute solo guarda el plan. No crea infraestructura cloud.
"""
import argparse
import concurrent.futures
import json
import subprocess
import sys
from pathlib import Path


def train_jobs(root, stage):
    cases = [("camera", a, shaping, 1) for shaping in ("goal", "none") for a in ("A0", "A2", "A3")]
    cases += [("camera", "A3", "goal", 3)]
    cases += [(s, a, "none", 1) for s in ("pose_marks", "local_marks") for a in ("A0", "A1", "A2", "A3")]
    if stage == "bit_entropy":
        cases = [("camera", "A3", "goal", w) for w in (1, 3)]
    seeds = [0] if stage in ("pilot", "bit_entropy") else [0, 1, 2]
    budget = 100_000 if stage == "pilot" else 2_000_000
    jobs = []
    for sensors, agent, shaping, weight in cases:
        for seed in seeds:
            name = f"{sensors}_{agent}_{shaping}_bit{weight}_s{seed}"
            run = root / "models" / name
            commands = [[sys.executable, "-m", "experiments.memory_diagnostics.train",
                         "--agent", agent, "--seed", str(seed), "--sensors", sensors,
                         "--bit-entropy-weight", str(weight), "--out", str(run),
                         "--set", f"total_timesteps={budget}", "--set", "n_envs=4",
                         "--set", f"env.shaping={shaping}"]]
            commands.extend(eval_commands(run, root / "eval" / name, agent,
                                          50 if stage == "pilot" else 100,
                                          2_000_000 if stage == "pilot" else 4_000_000))
            jobs.append({"name": name, "requested_train_steps": budget, "commands": commands})
    return jobs


def eval_commands(run, out, agent, episodes, env_seed):
    commands = []
    views = ["normal"]
    if agent in ("A2", "A3"):
        views += ["hidden", "random"]
    if agent == "A3":
        views += ["no_write"]
    for size in (3, 4):
        for view in views:
            commands.append([sys.executable, "-m", "experiments.memory_diagnostics.evaluate", str(run),
                             "--out", str(out / f"size{size}_{view}"), "--size", str(size),
                             "--episodes", str(episodes), "--env-seed", str(env_seed),
                             "--action-seed", "6000000", "--intervention", view, "--maps", "1"])
    return commands


def run_job(job, root):
    folder = root / "jobs" / job["name"]
    folder.mkdir(parents=True, exist_ok=True)
    for i, cmd in enumerate(job["commands"]):
        done = folder / f"{i:02}.done.json"
        if done.exists():
            if json.loads(done.read_text())["command"] != cmd:
                raise ValueError(f"El comando cambió: {done}")
            continue
        with (folder / f"{i:02}.log").open("w", encoding="utf-8") as log:
            result = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
        if result.returncode:
            return {"name": job["name"], "ok": False, "failed_command": i, "returncode": result.returncode}
        done.write_text(json.dumps({"command": cmd}), encoding="utf-8")
    return {"name": job["name"], "ok": True}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["pilot", "bit_entropy", "confirmation", "generalization"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--models", type=Path, help="Carpeta de corridas históricas para generalization")
    ap.add_argument("--execute", action="store_true")
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    if not 1 <= args.workers <= 4:
        ap.error("workers debe estar entre 1 y 4")
    missing = []
    if args.stage == "generalization":
        if not args.models:
            ap.error("Falta --models")
        jobs = []
        for agent in ("A0", "A1", "A2", "A3"):
            for seed in (0, 1, 2):
                name = f"{agent}_goal_s{seed}"
                run = args.models / name
                for f in ("model.zip", "run.yaml"):
                    if not (run / f).exists():
                        missing.append(str(run / f))
                jobs.append({"name": name, "requested_train_steps": 0,
                             "commands": eval_commands(run, args.out / "eval" / name, agent, 100, 2_000_000)})
    else:
        jobs = train_jobs(args.out, args.stage)
    plan = {"stage": args.stage, "jobs": jobs, "missing_files": missing,
            "requested_train_steps": sum(j["requested_train_steps"] for j in jobs),
            "note": "Pilot: una semilla/100k; bit_entropy: A3 pesos 1/3, semilla 0, 2M; confirmation: matriz completa, 3 semillas/2M. Test nuevo para las fases largas."}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "plan.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
    print(f"{len(jobs)} trabajos; {plan['requested_train_steps']:,} pasos solicitados; {len(missing)} archivos faltantes", flush=True)
    if not args.execute:
        return
    if missing:
        ap.error("Faltan modelos; ver plan.json. No se inició ninguna evaluación.")
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run_job, job, args.out) for job in jobs]
        for future in concurrent.futures.as_completed(futures):
            result = future.result()
            results.append(result)
            print(json.dumps(result), flush=True)
            (args.out / "status.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    if not all(r["ok"] for r in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
