import numpy as np
import pytest

from experiments.matched_memory.envs import MODES, make_env
from experiments.matched_memory.suite import plan


@pytest.mark.parametrize("mode", MODES)
def test_grid_mark_timing(mode):
    env = make_env("grid", mode)
    try:
        obs, _ = env.reset(seed=0)
        assert env.observation_space.contains(obs)
        assert obs[-1] == int(mode == "auto_after")
        u = env.unwrapped
        move = int(np.flatnonzero(u.paths[u.cell])[0])
        back = (move+2) % 4
        obs, _, term, trunc, _ = env.step([move, 1])
        assert not (term or trunc)
        assert obs[-1] == int(mode == "auto_after")
        obs, _, _, _, _ = env.step([back, 1])
        assert obs[-1] == int(mode != "none")
    finally:
        env.close()


def test_grid_hidden_and_blocked_writing_have_identical_task():
    a, b = make_env("grid", "learned", "hidden"), make_env("grid", "learned", "no_write")
    try:
        a.reset(seed=5); b.reset(seed=5)
        rng = np.random.default_rng(0)
        for _ in range(300):
            action = [int(rng.integers(4)), 1]
            oa, ra, ta, xa, ia = a.step(action)
            ob, rb, tb, xb, ib = b.step(action)
            np.testing.assert_array_equal(oa, ob)
            assert (ra, ta, xa) == (rb, tb, xb)
            if ta or xa:
                assert ia["metrics"]["steps"] == ib["metrics"]["steps"]
                assert ib["metrics"]["marked_cells"] == 0
                break
    finally:
        a.close(); b.close()


@pytest.mark.parametrize("mode", MODES)
def test_miniworld_render_skip_preserves_observations_rewards_and_dynamics(mode):
    # Comparación contra render real: no se sustituyen física ni colisiones.
    a, b = make_env("miniworld", mode, fast=False), make_env("miniworld", mode, fast=True)
    try:
        for seed in (0, 5):
            oa, _ = a.reset(seed=seed); ob, _ = b.reset(seed=seed)
            np.testing.assert_array_equal(oa, ob)
            assert a.observation_space.contains(oa)
            assert oa[-1] == int(mode == "auto_after")
            for action in ([2, 1], [0, 0], [2, 0], [1, 1])*6:
                oa, ra, ta, xa, _ = a.step(action)
                ob, rb, tb, xb, _ = b.step(action)
                np.testing.assert_array_equal(oa, ob)
                np.testing.assert_array_equal(a.unwrapped.agent.pos, b.unwrapped.agent.pos)
                np.testing.assert_array_equal(a.unwrapped.marks, b.unwrapped.marks)
                assert (ra, ta, xa) == (rb, tb, xb)
                assert ra == float(ta)
                if ta or xa:
                    break
    finally:
        a.close(); b.close()


def test_plan_has_matched_budgets_and_unique_outputs(tmp_path):
    jobs = plan(tmp_path)
    assert len(jobs) == 24
    assert sum(j["steps"] for j in jobs) == 24_000_000
    assert len({j["out"] for j in jobs}) == 24
    for kind in ("grid", "miniworld"):
        for mode in MODES:
            assert {j["seed"] for j in jobs if j["env"] == kind and j["mode"] == mode} == {0, 1, 2}
