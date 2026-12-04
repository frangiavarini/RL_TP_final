"""Entrenamientos nuevos y aislados; nunca sobrescribe corridas existentes."""
import argparse
import hashlib
import importlib.metadata
import json
import os
import sys
import time
from functools import partial
from pathlib import Path

import torch
import yaml
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CallbackList, CheckpointCallback
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecMonitor

from marcas.agents import AGENTS
from train import EpisodeMetricsCallback, apply_overrides, env_kwargs, git_commit
from .envs import make_env
from .policies import BitEntropyPolicy


def provenance():
    files = list(Path("experiments/memory_diagnostics").glob("*.py")) + [
        Path("marcas/env.py"), Path("marcas/agents.py"), Path("train.py")]
    return {"commit": os.environ.get("RL_SOURCE_COMMIT") or git_commit(),
            "source_sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files)},
            "versions": {p: importlib.metadata.version(p) for p in
                         ("miniworld", "gymnasium", "stable-baselines3", "sb3-contrib", "torch")}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", choices=list(AGENTS), required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--sensors", choices=["camera", "pose_marks", "local_marks"], default="camera")
    ap.add_argument("--bit-entropy-weight", type=float, default=1.0)
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--out", type=Path, required=True, help="Carpeta NUEVA de esta corrida")
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()
    if args.bit_entropy_weight != 1 and args.agent != "A3":
        ap.error("La intervención de entropía es solo para A3")
    cfg = apply_overrides(yaml.safe_load(Path(args.config).read_text(encoding="utf-8")), args.set)
    n_envs, steps = int(cfg["n_envs"]), int(cfg["total_timesteps"])
    if n_envs < 1 or steps < 1 or args.threads < 1 or args.bit_entropy_weight < 0:
        ap.error("Presupuesto, entornos y threads positivos; peso de entropía no negativo")
    torch.set_num_threads(args.threads)
    kw = env_kwargs(cfg, args.agent)
    cfg["total_timesteps"], cfg["n_envs"] = steps, n_envs
    meta = dict(agent=args.agent, seed=args.seed, recurrent=AGENTS[args.agent]["recurrent"],
                sensors=args.sensors, bit_entropy_weight=args.bit_entropy_weight,
                env_kwargs=kw, config=cfg, argv=sys.argv, **provenance())
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "run.yaml").write_text(yaml.safe_dump(meta, allow_unicode=True, sort_keys=False), encoding="utf-8")
    factories = [partial(make_env, kw, args.sensors) for _ in range(n_envs)]
    vec = SubprocVecEnv(factories, start_method="spawn") if n_envs > 1 else DummyVecEnv(factories)
    vec = VecMonitor(vec)
    try:
        common = dict(env=vec, seed=args.seed, device="cpu", verbose=1,
                      tensorboard_log=str(args.out / "tb"), **cfg["ppo"])
        if meta["recurrent"]:
            from sb3_contrib import RecurrentPPO
            model = RecurrentPPO("MultiInputLstmPolicy", policy_kwargs=cfg["recurrent"], **common)
        else:
            model = PPO(BitEntropyPolicy,
                        policy_kwargs={"bit_entropy_weight": args.bit_entropy_weight}, **common)
        # PPO inicializa las semillas; luego fijamos explícitamente el rango de ambientes.
        vec.seed(args.seed * 1000)
        callback = CallbackList([
            EpisodeMetricsCallback(),
            CheckpointCallback(save_freq=max(int(cfg["checkpoint_every"]) // n_envs, 1),
                               save_path=str(args.out / "checkpoints"), name_prefix="model")])
        started = time.monotonic()
        model.learn(steps, callback=callback)
        model.save(args.out / "model.zip")
        elapsed = time.monotonic() - started
        (args.out / "train_time.json").write_text(json.dumps({
            "seconds": elapsed, "requested_steps": steps, "actual_steps": model.num_timesteps,
            "fps": model.num_timesteps / elapsed}, indent=2), encoding="utf-8")
    finally:
        vec.close()


if __name__ == "__main__":
    main()
