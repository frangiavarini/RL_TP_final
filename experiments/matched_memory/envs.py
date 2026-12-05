"""Reutiliza la grilla de Fran y la física original de MiniWorld sin cambiarlas."""
from collections import deque

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from experiments.grid_memory import GridMemory, DIRECTIONS

MODES = ("none", "learned", "auto_before", "auto_after")


class GridReadout(GridMemory):
    def __init__(self, mode, hidden=False):
        self.condition = mode
        super().__init__("learned" if mode == "learned" else "none", hide_marks=hidden)
        self.observation_space = spaces.Box(-1., 1., (3,), dtype=np.float32)

    def observe(self, marked):
        obs = super().observe(marked)
        obs[:2] = 2 * obs[:2] - 1
        return obs

    def reset(self, **kwargs):
        obs, info = super().reset(**kwargs)
        if self.condition.startswith("auto_"):
            self.marks[self.cell] = True
            obs = self.observe(self.condition == "auto_after")
        return obs, info

    def step(self, action):
        obs, reward, term, trunc, info = super().step(action)
        if self.condition.startswith("auto_"):
            before = self.marks[self.cell]
            self.marks[self.cell] = True
            obs = self.observe(before if self.condition == "auto_before" else True)
        return obs, reward, term, trunc, info


class MiniReadout(gym.Wrapper):
    def __init__(self, mode, hidden=False, fast=True):
        from marcas.env import MarkedMaze

        class VectorMaze(MarkedMaze):
            # Solo se omiten imágenes descartadas. Se conservan construcción,
            # geometría, física, colisiones y el contexto OpenGL normal.
            def render_obs(self, frame_buffer=None):
                return np.zeros((60, 80, 3), dtype=np.uint8)

        cls = VectorMaze if fast else MarkedMaze
        mark_mode = "fixed" if mode.startswith("auto_") else mode
        super().__init__(cls(mark_mode=mark_mode, shaping="none", max_steps=300))
        self.condition, self.hidden = mode, hidden
        self.observation_space = spaces.Box(-1., 1., (5,), dtype=np.float32)

    def observation(self, previous=None):
        u = self.unwrapped
        width = u.num_cols*u.room_size + (u.num_cols-1)*u.gap_size
        height = u.num_rows*u.room_size + (u.num_rows-1)*u.gap_size
        cell = u.pos_to_cell(u.agent.pos)
        bit = u.marks[cell] if previous is None else previous[cell]
        if self.hidden:
            bit = 0
        return np.array([2*u.agent.pos[0]/width-1, 2*u.agent.pos[2]/height-1,
                         np.sin(u.agent.dir), np.cos(u.agent.dir), bit], dtype=np.float32)

    def reset(self, **kwargs):
        _, info = self.env.reset(**kwargs)
        previous = np.zeros_like(self.unwrapped.marks) if self.condition == "auto_before" else None
        return self.observation(previous), info

    def step(self, action):
        previous = self.unwrapped.marks.copy() if self.condition == "auto_before" else None
        _, original, term, trunc, info = self.env.step(action)
        # Recompensa común: +1 al éxito, 0 en otro caso. Sin shaping.
        return self.observation(previous), float(term), term, bool(trunc and not term), dict(info, original_reward=original)


class Measurements(gym.Wrapper):
    def __init__(self, env, kind, mode, view):
        super().__init__(env)
        self.kind, self.mode, self.view = kind, mode, view

    def cell(self):
        u = self.unwrapped
        return u.cell if self.kind == "grid" else u.pos_to_cell(u.agent.pos)

    def distance(self):
        u = self.unwrapped
        if self.kind == "miniworld":
            return int(u.goal_dist[self.cell()])  # distancia de grilla, NO acciones óptimas
        queue, seen = deque([(u.cell, 0)]), {u.cell}
        while queue:
            cell, dist = queue.popleft()
            if cell == u.goal:
                return dist
            for move, (dr, dc) in enumerate(DIRECTIONS):
                nxt = (cell[0]+dr, cell[1]+dc)
                if u.paths[*cell, move] and nxt not in seen:
                    seen.add(nxt)
                    queue.append((nxt, dist+1))
        raise RuntimeError("Objetivo inalcanzable")

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.visited = {self.cell()}
        self.steps = self.entries = self.revisits = self.writes = self.blocked = self.turns = self.ones = 0
        self.initial_distance = self.distance()
        return obs, info

    def step(self, action):
        action = np.array(action, dtype=int, copy=True)
        if self.view == "no_write":
            action[1] = 0
        old = self.cell()
        oldpos = None if self.kind == "grid" else self.unwrapped.agent.pos.copy()
        obs, reward, term, trunc, info = self.env.step(action)
        cell = self.cell()
        self.steps += 1
        if cell != old:
            self.entries += 1
            self.revisits += int(cell in self.visited)
            self.visited.add(cell)
        self.writes += int(self.mode == "learned" and action[1] == 1)
        self.ones += int(obs[-1] == 1)
        if self.kind == "grid":
            self.blocked += int(cell == old)
        else:
            self.turns += int(action[0] != 2)
            self.blocked += int(action[0] == 2 and np.linalg.norm(self.unwrapped.agent.pos-oldpos) < 1e-9)
        if term or trunc:
            info = dict(info, metrics=dict(
                success=int(term), steps=self.steps, revisit_frac=self.revisits/max(self.entries, 1),
                cells_visited=len(self.visited), entries=self.entries, initial_distance=self.initial_distance,
                blocked_fraction=self.blocked/self.steps, turn_fraction=self.turns/self.steps,
                write_rate=self.writes/self.steps, observed_one_rate=self.ones/self.steps,
                marked_cells=int(np.count_nonzero(self.unwrapped.marks)),
                terminated=bool(term), truncated=bool(trunc)))
        return obs, reward, term, trunc, info


class WallSensors(gym.ObservationWrapper):
    """Cuatro canales N/E/S/O; el control conserva los canales pero los pone en cero."""
    def __init__(self, env, walls):
        super().__init__(env)
        self.walls = walls
        self.observation_space = spaces.Box(-1., 1., (7,), dtype=np.float32)

    def observation(self, obs):
        accessible = self.unwrapped.paths[self.unwrapped.cell] if self.walls == "local" else np.zeros(4)
        return np.concatenate((obs, np.asarray(accessible, dtype=np.float32))).astype(np.float32)


def make_env(kind, mode, view="normal", fast=True, walls=None):
    if mode not in MODES or kind not in ("grid", "miniworld") or view not in ("normal", "hidden", "no_write"):
        raise ValueError((kind, mode, view))
    if view == "no_write" and mode != "learned":
        raise ValueError("no_write requiere escritura aprendida")
    if walls is not None and (kind != "grid" or walls not in ("blind", "local")):
        raise ValueError("Información de paredes: solo blind/local en grilla")
    env = GridReadout(mode, view == "hidden") if kind == "grid" else MiniReadout(mode, view == "hidden", fast)
    env = Measurements(env, kind, mode, view)
    return WallSensors(env, walls) if walls is not None else env
