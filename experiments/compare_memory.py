"""Entrena PPO y evalúa las condiciones sobre los mismos laberintos."""

import argparse
import csv
from pathlib import Path

import torch
import yaml
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env

from experiments.grid_memory import GridMemory


def evaluate(model, make_env, episodes):
    env = make_env()
    for seed in range(10_000, 10_000 + episodes):
        obs, _ = env.reset(seed=seed)
        torch.manual_seed(seed)
        success = timeout = False
        while not (success or timeout):
            action, _ = model.predict(obs)
            obs, _, success, timeout, info = env.step(action)
        metrics = info.get("episode_metrics", info)
        yield seed, int(success), metrics["steps"], metrics["revisit_frac"]
    env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env", choices=("grid", "miniworld"), default="grid")
    parser.add_argument("--steps", type=int, default=262_144)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.steps < 1 or args.episodes < 1:
        parser.error("--steps y --episodes tienen que ser positivos")

    torch.set_num_threads(1)
    config_path = Path(__file__).resolve().parents[1] / "configs/base.yaml"
    ppo = yaml.safe_load(config_path.read_text())["ppo"]
    out = args.out or Path("runs") / f"{args.env}_memory"
    out.mkdir(parents=True, exist_ok=True)
    if args.env == "miniworld":
        from experiments.miniworld_memory import MiniWorldMemory

        comparisons = [
            ("after", lambda: MiniWorldMemory(read_before=False), []),
            ("before", lambda: MiniWorldMemory(read_before=True), []),
        ]
    else:
        comparisons = [
            ("none", lambda: GridMemory("none"), []),
            ("learned", lambda: GridMemory("learned"),
             [("hidden", lambda: GridMemory("learned", hide_marks=True))]),
        ]

    with (out / "episodes.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["condition", "train_seed", "maze_seed", "success",
                         "steps", "revisit_frac"])
        for seed in args.seeds:
            for mode, make_env, controls in comparisons:
                env = make_vec_env(make_env, n_envs=4, seed=seed)
                model = PPO("MlpPolicy", env, seed=seed, device="cpu", **ppo)
                model.learn(total_timesteps=args.steps)
                model.save(out / f"{mode}_{seed}")
                env.close()

                for condition, make_test_env in [(mode, make_env), *controls]:
                    rows = list(evaluate(model, make_test_env, args.episodes))
                    writer.writerows((condition, seed, *row) for row in rows)
                    file.flush()
                    success = sum(row[1] for row in rows) / len(rows)
                    print(f"{condition}, semilla {seed}: {success:.1%}", flush=True)


if __name__ == "__main__":
    main()
