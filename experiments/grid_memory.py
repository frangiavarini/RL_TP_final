"""Comparación sin cámara en un laberinto nuevo en cada episodio."""

import gymnasium as gym
import numpy as np
from gymnasium import spaces

DIRECTIONS = ((-1, 0), (0, 1), (1, 0), (0, -1))


def maze_paths(size, rng):
    """Abre pasajes con una búsqueda en profundidad aleatoria."""
    paths = np.zeros((size, size, len(DIRECTIONS)), dtype=bool)
    visited = {(0, 0)}
    stack = [(0, 0)]
    while stack:
        row, col = stack[-1]
        options = []
        for move, (dr, dc) in enumerate(DIRECTIONS):
            cell = (row + dr, col + dc)
            if 0 <= cell[0] < size and 0 <= cell[1] < size and cell not in visited:
                options.append((move, cell))
        if options:
            move, cell = options[rng.integers(len(options))]
            paths[row, col, move] = True
            paths[*cell, (move + 2) % len(DIRECTIONS)] = True
            visited.add(cell)
            stack.append(cell)
        else:
            stack.pop()
    return paths


class GridMemory(gym.Env):
    def __init__(self, mode, size=9, max_steps=300, hide_marks=False):
        self.mode = mode
        self.size = size
        self.max_steps = max_steps
        self.hide_marks = hide_marks
        self.observation_space = spaces.Box(0.0, 1.0, (3,), dtype=np.float32)
        self.action_space = spaces.MultiDiscrete([len(DIRECTIONS), 2])

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.paths = maze_paths(self.size, self.np_random)
        start, goal = self.np_random.choice(self.size ** 2, 2, replace=False)
        self.cell = divmod(int(start), self.size)
        self.goal = divmod(int(goal), self.size)
        self.marks = np.zeros((self.size, self.size), dtype=bool)
        self.visited = {self.cell}
        self.steps = self.entries = self.revisits = 0
        return self.observe(False), {"cell": self.cell, "revisit": False}

    def observe(self, marked):
        row, col = self.cell
        return np.array([row / (self.size - 1), col / (self.size - 1),
                         marked and not self.hide_marks], dtype=np.float32)

    def step(self, action):
        move, write = action
        if self.mode == "learned" and write:
            self.marks[self.cell] = True
        revisit = False
        if self.paths[*self.cell, move]:
            row, col = self.cell
            dr, dc = DIRECTIONS[move]
            self.cell = (row + dr, col + dc)
            revisit = self.cell in self.visited
            self.entries += 1
            self.revisits += int(revisit)
            self.visited.add(self.cell)

        marked = self.marks[self.cell]
        self.steps += 1
        success = self.cell == self.goal
        timeout = self.steps >= self.max_steps and not success
        info = {"cell": self.cell, "revisit": revisit, "steps": self.steps,
                "revisit_frac": self.revisits / max(1, self.entries)}
        return self.observe(marked), float(success), success, timeout, info
