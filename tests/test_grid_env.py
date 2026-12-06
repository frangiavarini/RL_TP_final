import gymnasium as gym
import numpy as np
import pytest

import marcas  # noqa: F401
from marcas.grid_env import DIRS


def make(**kw):
    env = gym.make("MarkedGrid-v0", **kw).unwrapped
    env.reset(seed=0)
    return env


def free_move(env):
    """Una dirección hacia la que se puede avanzar desde la celda actual."""
    r, c = env.agent_cell
    return next(k for k, (dr, dc) in enumerate(DIRS) if env.accessible((r, c), (r + dr, c + dc)))


def test_spaces_and_obs():
    env = make()
    obs, _ = env.reset(seed=1)
    assert env.observation_space.contains(obs)
    assert obs["pos"].sum() == 2
    assert env.action_space.nvec.tolist() == [4, 2]


@pytest.mark.parametrize("seed", range(20))
def test_maze_connected_and_room_walls(seed):
    env = make()
    env.reset(seed=seed)
    assert (env._bfs((0, 0)) >= 0).all()
    # 3x3 habitaciones en árbol: 8 conexiones (16 pares dirigidos)
    assert len(env._connected) == 2 * (env.num_rows * env.num_cols - 1)
    assert env.agent_cell != env.goal_cell


def test_walls_block_movement():
    env = make()
    for seed in range(50):
        env.reset(seed=seed)
        r, c = env.agent_cell
        blocked = [k for k, (dr, dc) in enumerate(DIRS) if not env.accessible((r, c), (r + dr, c + dc))]
        if blocked:
            env.step([blocked[0], 0])
            assert env.agent_cell == (r, c)
            return
    pytest.fail("no se encontró una celda con pared")


def test_write_semantics_and_neighbor_obs():
    env = make(mark_mode="learned")
    start = env.agent_cell
    k = free_move(env)
    obs, *_ = env.step([k, 1])            # escribe en start y se mueve
    assert env.marks[start] == 1
    back = (k + 2) % 4                     # start queda en la dirección opuesta
    assert obs["marks"][(1 + back) * 2 + 1] == 1
    assert obs["marks"][0] == 1            # la celda actual no está marcada
    env.step([back, 0])                    # vuelve: 0 no borra
    assert env.marks[start] == 1


def test_none_mode_ignores_bit():
    env = make(mark_mode="none")
    obs, *_ = env.step([free_move(env), 1])
    assert env.marks.sum() == 0
    assert obs["marks"][[1, 3, 5, 7, 9]].sum() == 0


def test_fixed_mode_marks_visited():
    env = make(mark_mode="fixed")
    start = env.agent_cell
    env.step([free_move(env), 0])
    assert env.marks[start] == 1 and env.marks[env.agent_cell] == 1


def test_hidden_view_hides_but_records():
    env = make(mark_mode="learned", mark_view="hidden")
    obs, *_ = env.step([free_move(env), 1])
    assert env.marks.sum() == 1
    assert obs["marks"][[1, 3, 5, 7, 9]].sum() == 0


def test_goal_terminates_with_base_reward():
    env = make()
    env.reset(seed=3)
    # camino más corto hacia el objetivo usando la distancia BFS
    for _ in range(200):
        r, c = env.agent_cell
        k = min((k for k, (dr, dc) in enumerate(DIRS) if env.accessible((r, c), (r + dr, c + dc))),
                key=lambda k: env.goal_dist[r + DIRS[k][0], c + DIRS[k][1]])
        _, rew, term, trunc, info = env.step([k, 0])
        if term:
            break
    assert term and not trunc
    assert rew == pytest.approx(1 - 0.2 * env.step_count / env.max_episode_steps)
    assert info["episode_metrics"]["success"] == 1.0


def test_truncation():
    env = make(max_steps=5)
    env.goal_cell = (-1, -1)               # inalcanzable
    for _ in range(5):
        _, _, term, trunc, info = env.step([0, 0])
    assert trunc and not term and info["episode_metrics"]["success"] == 0.0


# ---------------------------------------------------------------- modo egocéntrico
def test_egocentric_spaces():
    env = make(egocentric=True)
    obs, _ = env.reset(seed=1)
    assert env.observation_space.contains(obs)
    assert env.action_space.nvec.tolist() == [3, 2]
    assert obs["heading"][env.heading] == 1 and obs["heading"].sum() == 1


def test_egocentric_turns_and_forward():
    env = make(egocentric=True, mark_mode="none")
    env.reset(seed=3)
    cell, h = env.agent_cell, env.heading
    env.step([0, 0])  # girar izquierda: no se mueve, cuesta un paso
    assert env.agent_cell == cell and env.heading == (h - 1) % 4 and env.step_count == 1
    env.step([1, 0])
    env.step([1, 0])
    assert env.heading == (h + 1) % 4
    # buscar una orientación libre y avanzar
    k = free_move(env)
    while env.heading != k:
        env.step([1, 0])
    env.step([2, 0])
    assert env.agent_cell == (cell[0] + DIRS[k][0], cell[1] + DIRS[k][1])


def test_egocentric_marks_vector_is_relative():
    env = make(egocentric=True, mark_mode="learned")
    env.reset(seed=5)
    r, c = env.agent_cell
    env.marks[:] = 0
    for k, (dr, dc) in enumerate(DIRS):
        if env.in_grid((r + dr, c + dc)):
            env.marks[r + dr, c + dc] = 1
            for heading in range(4):
                env.heading = heading
                vec = env._obs()["marks"]
                slot = 1 + env.neighbor_dirs().index(k)  # 0 es la celda actual
                assert vec[2 * slot + 1] == 1
                # la accesibilidad sigue el mismo orden
                assert vec[10 + slot - 1] == float(env.accessible((r, c), (r + dr, c + dc)))
            env.marks[r + dr, c + dc] = 0


def test_egocentric_left_of_north_is_west():
    env = make(egocentric=True)
    env.heading = 0
    assert env.neighbor_dirs() == [0, 3, 1, 2]  # adelante N, izq. O, der. E, atrás S
