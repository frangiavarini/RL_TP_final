"""Evaluación pareada y reproducible, compatible con modelos viejos y nuevos."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import yaml
from stable_baselines3.common.utils import set_random_seed

from evaluate import draw_map, load_model
from .envs import make_env
from .train import provenance


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--size", type=int, default=3)
    ap.add_argument("--max-steps", type=int, default=300)
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--env-seed", type=int, default=2_000_000, help="Conjunto nuevo; no reutiliza el test histórico")
    ap.add_argument("--action-seed", type=int, default=3_000_000)
    ap.add_argument("--intervention", choices=["normal", "hidden", "random", "no_write", "current_only"], default="normal")
    ap.add_argument("--maps", type=int, default=3)
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()
    if min(args.size, args.max_steps, args.episodes, args.threads) < 1:
        ap.error("Tamaño, pasos, episodios y threads deben ser positivos")
    torch.set_num_threads(args.threads)
    meta = yaml.safe_load((args.run / "run.yaml").read_text(encoding="utf-8"))
    kw = dict(meta["env_kwargs"], num_rows=args.size, num_cols=args.size, max_steps=args.max_steps)
    model_path = args.run / "model.zip"
    model = load_model(args.run, "model.zip", meta["recurrent"], "cpu")
    env = make_env(kw, meta.get("sensors", "camera"), args.intervention)
    try:
        args.out.mkdir(parents=True, exist_ok=False)
        manifest = {**vars(args), "run": str(args.run), "out": str(args.out),
                    "env_kwargs": kw, "sensors": meta.get("sensors", "camera"),
                    "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
                    "deterministic": False, **provenance()}
        (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        episodes = []
        with (args.out / "steps.csv").open("w", newline="", encoding="utf-8") as f:
            fields = ["episode", "t", "row", "col", "move", "value", "n_open", "visits_to_cell",
                      "already_marked", "dist_goal", "wrote", "reward_base", "reward_shaping", "terminated", "truncated"]
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            for ep in range(args.episodes):
                # Seed por episodio: los episodios largos no desplazan el RNG de los siguientes.
                set_random_seed(args.action_seed + ep)
                obs, _ = env.reset(seed=args.env_seed + ep)
                u, state, start = env.unwrapped, None, np.ones((1,), dtype=bool)
                base_sum = shape_sum = 0.0
                d0 = int(u.goal_dist[u.pos_to_cell(u.agent.pos)])
                t = 0
                while True:
                    cell = u.pos_to_cell(u.agent.pos)
                    row = dict(episode=ep, t=t, row=cell[0], col=cell[1],
                               n_open=u.n_open(cell), visits_to_cell=u.trajectory.count(cell),
                               already_marked=int(u.marks[cell]), dist_goal=int(u.goal_dist[cell]))
                    if meta["recurrent"]:
                        action, state = model.predict(obs, state=state, episode_start=start, deterministic=False)
                        start[:] = False
                    else:
                        action, _ = model.predict(obs, deterministic=False)
                    obs, _, term, trunc, info = env.step(action)
                    base_sum += info["reward_base"]
                    shape_sum += info["reward_shaping"]
                    writer.writerow(dict(row, move=int(action[0]), value=int(action[1]),
                                         wrote=info["wrote"],
                                         reward_base=info["reward_base"], reward_shaping=info["reward_shaping"],
                                         terminated=term, truncated=trunc))
                    t += 1
                    if term or trunc:
                        break
                episodes.append(dict(info["episode_metrics"], episode=ep, seed=args.env_seed + ep,
                                     action_seed=args.action_seed + ep, d0=d0, terminated=term, truncated=trunc,
                                     return_shaping=shape_sum, return_training=base_sum + shape_sum))
                if ep < args.maps:
                    draw_map(u, args.out / f"ep{ep:03}.png", f"{meta['agent']} {args.intervention}: {t} pasos")
        with (args.out / "episodes.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(episodes[0]))
            writer.writeheader()
            writer.writerows(episodes)
        successes = [e for e in episodes if e["success"]]
        summary = {k: float(np.mean([e[k] for e in episodes])) for k in
                   ["success", "steps", "revisit_frac", "write_rate", "return_base", "return_shaping", "return_training"]}
        summary.update(n=len(episodes), steps_success=float(np.mean([e["steps"] for e in successes])) if successes else None)
        (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps(summary, indent=2))
    finally:
        env.close()


if __name__ == "__main__":
    main()
