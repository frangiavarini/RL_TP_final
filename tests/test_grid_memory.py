import numpy as np

from experiments.grid_memory import GridMemory


def test_mark_distinguishes_first_visit_from_revisit():
    env = GridMemory("learned")
    hidden = GridMemory("learned", hide_marks=True)
    baseline = GridMemory("none")
    for maze in (env, hidden, baseline):
        maze.reset(seed=0)

    np.testing.assert_array_equal(env.paths, baseline.paths)
    assert (env.cell, env.goal) == (hidden.cell, hidden.goal)
    move = int(np.flatnonzero(env.paths[env.cell])[0])
    back = (move + 2) % 4

    for maze, expected in ((env, 1), (hidden, 0), (baseline, 0)):
        first, _, success, timeout, first_info = maze.step([move, 0])
        assert not success and not timeout
        maze.step([back, 1])
        revisit, _, _, _, revisit_info = maze.step([move, 0])

        assert first_info["cell"] == revisit_info["cell"]
        assert not first_info["revisit"] and revisit_info["revisit"]
        np.testing.assert_array_equal(first[:2], revisit[:2])
        assert first[-1] == 0
        assert revisit[-1] == expected


def test_timeout_is_a_truncation():
    env = GridMemory("none", max_steps=1)
    env.reset(seed=0)
    blocked = int(np.flatnonzero(~env.paths[env.cell])[0])
    _, reward, terminated, truncated, _ = env.step([blocked, 0])
    assert (reward, terminated, truncated) == (0.0, False, True)
