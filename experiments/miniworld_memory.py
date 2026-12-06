"""Lectura de la marca antes o después del marcado automático."""

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from marcas.env import MarkedMaze


class MiniWorldMemory(gym.ObservationWrapper):
    def __init__(self, read_before=False):
        super().__init__(MarkedMaze(mark_mode="fixed", shaping="none",
                                   obs_marks_vector=True))
        self.read_before = read_before
        self.observation_space = spaces.Box(-1.0, 1.0, (5,), dtype=np.float32)

    def reset(self, **kwargs):
        self.previous_marks = None
        return super().reset(**kwargs)

    def step(self, action):
        if self.read_before:
            self.previous_marks = self.env.marks.copy()
        return super().step(action)

    def observation(self, obs):
        env = self.env
        x, _, z = env.agent.pos
        width = env.num_cols * env.room_size + (env.num_cols - 1) * env.gap_size
        height = env.num_rows * env.room_size + (env.num_rows - 1) * env.gap_size
        marked = obs["marks"][1]
        if self.read_before:
            marked = 0 if self.previous_marks is None else self.previous_marks[
                env.pos_to_cell(env.agent.pos)
            ]
        return np.array([2 * x / width - 1, 2 * z / height - 1,
                         np.sin(env.agent.dir), np.cos(env.agent.dir), marked],
                        dtype=np.float32)


def trace():
    for read_before in (False, True):
        env = MiniWorldMemory(read_before)
        try:
            obs, info = env.reset(seed=0)
            print(f"Lectura previa: {read_before}")
            start = info["cell"]
            print(start, "inicio", int(obs[-1]))
            # Avanza hasta entrar en otra celda y regresa por el mismo camino.
            for _ in range(12):
                obs, _, success, timeout, info = env.step([2, 0])
                if info["entered"] or success or timeout:
                    break
            if not info["entered"] or success or timeout:
                raise RuntimeError("La traza no alcanzó una celda nueva")
            if int(obs[-1]) != int(not read_before):
                raise RuntimeError("La marca de la primera visita no es la esperada")
            print(info["cell"], "primera visita", int(obs[-1]))
            for action in (0, 0, 0, 0, 2):
                obs, _, success, timeout, info = env.step([action, 0])
                if success or timeout:
                    raise RuntimeError("El episodio terminó antes de la revisita")
            if not info["revisit"] or info["cell"] != start:
                raise RuntimeError("La traza no volvió a la celda inicial")
            if int(obs[-1]) != 1:
                raise RuntimeError("La celda revisitada debería estar marcada")
            print(info["cell"], "revisita", int(obs[-1]))
        finally:
            env.close()


if __name__ == "__main__":
    trace()
