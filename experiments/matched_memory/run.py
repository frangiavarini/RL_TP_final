"""Una corrida finita: entrenamiento, checkpoint final y evaluación separada."""
import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.utils import set_random_seed

from .envs import MODES, make_env


def write_json(path, data):
    path = Path(path)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    temp.replace(path)


def save_model(model, path):
    temp = path.with_name(path.stem + ".pending.zip")
    model.save(temp)
    temp.replace(path)


class Progress(BaseCallback):
    def __init__(self, out):
        super().__init__()
        self.out, self.last = out, 0
        self.started = time.monotonic()

    def _on_step(self):
        if self.num_timesteps - self.last >= 16384:
            elapsed = time.monotonic() - self.started
            write_json(self.out / "progress.json", dict(steps=self.num_timesteps, seconds=elapsed,
                                                       fps=self.num_timesteps/max(elapsed, 1)))
            self.last = self.num_timesteps
        if self.num_timesteps % 250000 == 0:
            save_model(self.model, self.out / f"checkpoint_{self.num_timesteps}.zip")
        return True


def evaluate(model, kind, mode, view, episodes, walls=None, env_seed=8_000_000, action_seed_base=9_000_000, legal_random=False):
    env, rows = make_env(kind, mode, view, walls=walls), []
    try:
        for ep in range(episodes):
            seed, action_seed = env_seed+ep, action_seed_base+ep
            set_random_seed(action_seed)
            obs, _ = env.reset(seed=seed)
            env.action_space.seed(action_seed)
            while True:
                action = env.action_space.sample() if model is None else model.predict(obs, deterministic=False)[0]
                if legal_random:
                    legal = np.flatnonzero(obs[-4:])
                    action = np.array([env.action_space.np_random.choice(legal), 0])
                obs, reward, term, trunc, info = env.step(action)
                if term or trunc:
                    rows.append(dict(env=kind, mode=mode, view=view, maze_seed=seed,
                                     action_seed=action_seed, **info["metrics"]))
                    break
    finally:
        env.close()
    return rows


def save_eval(out, name, rows):
    path = out / f"{name}.csv"
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    temp.replace(path)
    keys = ("success", "steps", "revisit_frac", "cells_visited", "entries", "initial_distance",
            "blocked_fraction", "turn_fraction", "write_rate", "observed_one_rate", "marked_cells")
    summary = {k: float(np.mean([r[k] for r in rows])) for k in keys}
    summary["episodes"] = len(rows)
    write_json(out / f"{name}.json", summary)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", choices=("grid", "miniworld"), required=True)
    ap.add_argument("--mode", choices=MODES, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=1_000_000)
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--random", action="store_true")
    ap.add_argument("--walls", choices=("blind", "local"))
    ap.add_argument("--env-seed", type=int, default=8_000_000)
    ap.add_argument("--action-seed", type=int, default=9_000_000)
    ap.add_argument("--legal-random", action="store_true")
    args = ap.parse_args()
    if min(args.steps, args.episodes) < 1:
        ap.error("Presupuestos positivos")
    if args.walls and args.env != "grid":
        ap.error("walls solo aplica a grilla")
    if args.legal_random and not (args.random and args.walls == "local"):
        ap.error("legal-random requiere random y walls local")
    torch.set_num_threads(1)
    args.out.mkdir(parents=True, exist_ok=False)
    config = yaml.safe_load(Path("configs/base.yaml").read_text(encoding="utf-8"))["ppo"]
    sources = list(Path("experiments/matched_memory").glob("*.py")) + list(Path("experiments/wall_information").glob("*.py")) + [Path("experiments/grid_memory.py"), Path("marcas/env.py"), Path("configs/base.yaml")]
    write_json(args.out / "manifest.json", dict(
        **{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        ppo=config, n_envs=4, reward="1 on success, 0 otherwise; no shaping", horizon=300,
        source_commit=os.environ.get("RL_SOURCE_COMMIT", "local"),
        source_sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        versions={p: importlib.metadata.version(p) for p in ("torch", "gymnasium", "miniworld", "stable-baselines3")},
        fast_render=True, eval_env_seed=args.env_seed, eval_action_seed=args.action_seed))
    eval_options = dict(walls=args.walls, env_seed=args.env_seed, action_seed_base=args.action_seed)
    if args.random:
        save_eval(args.out, "normal", evaluate(None, args.env, "none", "normal", args.episodes,
                                             legal_random=args.legal_random, **eval_options))
        write_json(args.out / "result.json", dict(ok=True, random=True))
        return
    env = make_vec_env(lambda: make_env(args.env, args.mode, walls=args.walls), n_envs=4, seed=args.seed*1000)
    try:
        model = PPO("MlpPolicy", env, seed=args.seed, device="cpu", verbose=0,
                    tensorboard_log=str(args.out / "tb"), **config)
        env.seed(args.seed*1000)
        started = time.monotonic()
        model.learn(args.steps, callback=Progress(args.out))
        elapsed = time.monotonic()-started
        save_model(model, args.out / "model.zip")
        write_json(args.out / "train_time.json", dict(seconds=elapsed, requested_steps=args.steps,
                                                     actual_steps=model.num_timesteps, fps=model.num_timesteps/elapsed))
    finally:
        env.close()
    # Evaluar el artefacto guardado, no solo el objeto en memoria.
    model = PPO.load(args.out / "model.zip", device="cpu")
    views = ["normal"] + (["hidden"] if args.mode != "none" else [])
    if args.mode == "learned":
        views.append("no_write")
    for view in views:
        save_eval(args.out, view, evaluate(model, args.env, args.mode, view, args.episodes, **eval_options))
    write_json(args.out / "result.json", dict(ok=True, actual_steps=model.num_timesteps, views=views,
        model_sha256=hashlib.sha256((args.out / "model.zip").read_bytes()).hexdigest()))


if __name__ == "__main__":
    main()
