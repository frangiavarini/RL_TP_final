"""Versión en grilla 2D del laberinto con marcas, SIN imagen.

El agente conoce su posición, pero no ve el laberinto ni el objetivo: solo sabe
qué marca hay en su celda y en las 4 vecinas, y si hay pared hacia cada lado.
Así la única forma de recordar por dónde ya pasó es la memoria (LSTM o marcas).

Laberinto: mismo generador que MiniWorld Maze (DFS sobre num_rows x num_cols
habitaciones de room_size x room_size celdas; las habitaciones conectadas se
abren en todo el ancho), así que con 3x3 habitaciones es una grilla de 9x9.
Agente y objetivo en celdas al azar (distintas). El objetivo solo se detecta al
pisarlo.

Acción: MultiDiscrete([4, 2**n_bits]) = (movimiento, valor a escribir).
    movimiento: 0 norte (fila-1), 1 este (col+1), 2 sur (fila+1), 3 oeste (col-1).
    Contra una pared el agente no se mueve (pero el paso cuenta).
    valor: igual que en MarkedMaze: v > 0 escribe en la celda actual ANTES de
    moverse; 0 no borra.

Observación (Dict):
    pos:   one-hot de la fila (grid_rows) concatenado con one-hot de la columna (grid_cols).
    marks: one-hot de la marca en [actual, N, E, S, O] (5 * n_vals) + 4 flags de
           "se puede pasar" hacia N, E, S, O.

egocentric=True (para comparar con MiniWorld): el agente tiene una orientación
    (N/E/S/O, al azar al inicio) y se mueve como en MiniWorld:
    movimiento: 0 girar izq., 1 girar der., 2 avanzar (girar también cuesta un paso).
    La observación agrega "heading" (one-hot de 4) y el vector de marcas pasa a
    ser egocéntrico: [actual, adelante, izquierda, derecha, atrás] + accesibilidad
    de [adelante, izquierda, derecha, atrás], igual que MarkedMaze sin imagen.

mark_mode, mark_view, shaping, recompensa y métricas: igual que MarkedMaze
(ver marcas/env.py). Recompensa base: 1 - 0.2 * pasos / max_steps al llegar.
"""
from __future__ import annotations

from collections import deque

import gymnasium as gym
import numpy as np
from gymnasium import spaces

DIRS = [(-1, 0), (0, 1), (1, 0), (0, -1)]  # N, E, S, O  (drow, dcol)


class MarkedGrid(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        num_rows: int = 3,
        num_cols: int = 3,
        room_size: int = 3,
        max_steps: int = 300,
        mark_mode: str = "learned",
        n_bits: int = 1,
        shaping: str = "none",
        shaping_coef: float = 1.0,
        gamma: float = 0.99,
        mark_view: str = "normal",
        random_mark_prob: float = 0.3,
        obs_marks_vector: bool = True,  # se acepta por compatibilidad con configs/base.yaml
        egocentric: bool = False,
    ):
        assert mark_mode in ("none", "fixed", "learned")
        assert shaping in ("none", "goal", "expl")
        assert mark_view in ("normal", "hidden", "random")
        self.num_rows, self.num_cols, self.room_size = num_rows, num_cols, room_size
        self.grid_rows, self.grid_cols = num_rows * room_size, num_cols * room_size
        self.n_cells = self.grid_rows * self.grid_cols
        self.max_episode_steps = max_steps
        self.mark_mode, self.mark_view = mark_mode, mark_view
        self.n_bits, self.n_vals = n_bits, 2 ** n_bits
        self.shaping, self.shaping_coef, self.gamma = shaping, shaping_coef, gamma
        self.random_mark_prob = random_mark_prob
        self.egocentric = egocentric
        self.heading = 0

        self.action_space = spaces.MultiDiscrete([3 if egocentric else 4, self.n_vals])
        obs = {
            "pos": spaces.Box(0.0, 1.0, (self.grid_rows + self.grid_cols,), dtype=np.float32),
            "marks": spaces.Box(0.0, 1.0, (5 * self.n_vals + 4,), dtype=np.float32),
        }
        if egocentric:
            obs["heading"] = spaces.Box(0.0, 1.0, (4,), dtype=np.float32)
        self.observation_space = spaces.Dict(obs)

    # ------------------------------------------------------------------ laberinto
    def _gen_maze(self):
        """DFS sobre habitaciones, como miniworld.envs.maze.Maze._gen_world."""
        self._connected = set()
        visited = set()

        def visit(i, j):
            visited.add((i, j))
            order = list(range(4))
            self.np_random.shuffle(order)
            for k in order:
                dj, di = DIRS[k]  # (drow, dcol) sobre habitaciones
                ni, nj = i + di, j + dj
                if 0 <= ni < self.num_cols and 0 <= nj < self.num_rows and (ni, nj) not in visited:
                    self._connected.add(((j, i), (nj, ni)))
                    self._connected.add(((nj, ni), (j, i)))
                    visit(ni, nj)

        visit(0, 0)

    def in_grid(self, cell) -> bool:
        return 0 <= cell[0] < self.grid_rows and 0 <= cell[1] < self.grid_cols

    def accessible(self, a, b) -> bool:
        if not (self.in_grid(a) and self.in_grid(b)):
            return False
        if abs(a[0] - b[0]) + abs(a[1] - b[1]) != 1:
            return False
        ra = (a[0] // self.room_size, a[1] // self.room_size)
        rb = (b[0] // self.room_size, b[1] // self.room_size)
        return ra == rb or (ra, rb) in self._connected

    def _bfs(self, src) -> np.ndarray:
        dist = np.full((self.grid_rows, self.grid_cols), -1, dtype=np.int32)
        dist[src] = 0
        q = deque([src])
        while q:
            c = q.popleft()
            for dr, dc in DIRS:
                n = (c[0] + dr, c[1] + dc)
                if self.in_grid(n) and dist[n] < 0 and self.accessible(c, n):
                    dist[n] = dist[c] + 1
                    q.append(n)
        return dist

    def n_open(self, cell) -> int:
        return sum(self.accessible(cell, (cell[0] + dr, cell[1] + dc)) for dr, dc in DIRS)

    def neighbor_dirs(self) -> list[int]:
        """Índices en DIRS de las 4 vecinas, en el orden del vector de marcas."""
        if not self.egocentric:
            return [0, 1, 2, 3]  # N, E, S, O
        h = self.heading
        return [h, (h - 1) % 4, (h + 1) % 4, (h + 2) % 4]  # adelante, izq., der., atrás

    def current_cell(self):
        return self.agent_cell

    # ------------------------------------------------------------------ obs
    def _visible_marks(self) -> np.ndarray:
        if self.mark_mode == "none" or self.mark_view == "hidden":
            return np.zeros_like(self.marks)
        if self.mark_view == "random":
            return self.random_marks
        return self.marks

    def _obs(self):
        r, c = self.agent_cell
        pos = np.zeros(self.grid_rows + self.grid_cols, dtype=np.float32)
        pos[r] = 1.0
        pos[self.grid_rows + c] = 1.0
        vis = self._visible_marks()
        vec = np.zeros(5 * self.n_vals + 4, dtype=np.float32)
        cells = [(r, c)] + [(r + DIRS[k][0], c + DIRS[k][1]) for k in self.neighbor_dirs()]
        for k, cell in enumerate(cells):
            v = int(vis[cell]) if self.in_grid(cell) else 0
            vec[k * self.n_vals + v] = 1.0
        for k, cell in enumerate(cells[1:]):
            vec[5 * self.n_vals + k] = float(self.accessible((r, c), cell))
        o = {"pos": pos, "marks": vec}
        if self.egocentric:
            o["heading"] = np.eye(4, dtype=np.float32)[self.heading]
        return o

    def _phi(self) -> float:
        if self.shaping == "goal":
            return -float(self.goal_dist[self.agent_cell]) / self.goal_dist_max
        if self.shaping == "expl":
            return len(self.visited) / self.n_cells
        return 0.0

    # ------------------------------------------------------------------ gym API
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._gen_maze()
        cells = [(r, c) for r in range(self.grid_rows) for c in range(self.grid_cols)]
        i, j = self.np_random.choice(len(cells), size=2, replace=False)
        self.agent_cell, self.goal_cell = cells[i], cells[j]
        self.heading = int(self.np_random.integers(4)) if self.egocentric else 0
        self.marks = np.zeros((self.grid_rows, self.grid_cols), dtype=np.int8)
        self.random_marks = np.zeros_like(self.marks)
        if self.mark_view == "random":
            rnd = self.np_random.random(self.marks.shape) < self.random_mark_prob
            vals = self.np_random.integers(1, self.n_vals, self.marks.shape)
            self.random_marks = np.where(rnd, vals, 0).astype(np.int8)
        self.step_count = 0
        self.visited = {self.agent_cell}
        self.trajectory = [self.agent_cell]
        self.n_entries = self.n_revisits = self.n_writes = 0
        self.return_base = 0.0
        self.goal_dist = self._bfs(self.goal_cell)
        self.goal_dist_max = max(int(self.goal_dist.max()), 1)
        if self.mark_mode == "fixed":
            self.marks[self.agent_cell] = 1
        self._phi_prev = self._phi()
        return self._obs(), {"cell": self.agent_cell}

    def step(self, action):
        move, value = int(action[0]), int(action[1])
        cell_before = self.agent_cell
        if self.mark_mode == "learned" and value > 0:
            self.marks[cell_before] = value
            self.n_writes += 1

        if self.egocentric and move < 2:
            self.heading = (self.heading + (-1 if move == 0 else 1)) % 4
        else:
            dr, dc = DIRS[self.heading if self.egocentric else move]
            nxt = (cell_before[0] + dr, cell_before[1] + dc)
            if self.accessible(cell_before, nxt):
                self.agent_cell = nxt
        self.step_count += 1
        cell = self.agent_cell

        entered = cell != cell_before
        revisit = entered and cell in self.visited
        if entered:
            self.n_entries += 1
            self.n_revisits += int(revisit)
            self.visited.add(cell)
            self.trajectory.append(cell)
        if self.mark_mode == "fixed":
            self.marks[cell] = 1

        terminated = cell == self.goal_cell
        truncated = (not terminated) and self.step_count >= self.max_episode_steps
        reward_base = 1.0 - 0.2 * self.step_count / self.max_episode_steps if terminated else 0.0
        self.return_base += reward_base
        shaping_r = 0.0
        if self.shaping != "none":
            phi_next = 0.0 if terminated else self._phi()
            shaping_r = self.shaping_coef * (self.gamma * phi_next - self._phi_prev)
            self._phi_prev = phi_next

        info = dict(reward_base=reward_base, reward_shaping=shaping_r, cell=cell, entered=entered,
                    revisit=revisit, wrote=bool(self.mark_mode == "learned" and value > 0))
        if terminated or truncated:
            info["episode_metrics"] = self.episode_metrics(success=terminated)
        return self._obs(), reward_base + shaping_r, terminated, truncated, info

    def episode_metrics(self, success: bool) -> dict:
        return {
            "success": float(success),
            "steps": int(self.step_count),
            "return_base": float(self.return_base),
            "revisit_frac": self.n_revisits / max(self.n_entries, 1),
            "cells_visited": len(self.visited),
            "write_rate": self.n_writes / max(self.step_count, 1),
            "marked_cells": int((self.marks > 0).sum()),
        }
