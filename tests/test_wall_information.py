import numpy as np
import pytest

from experiments.matched_memory.envs import MODES, make_env
from experiments.matched_memory.run import evaluate
from experiments.wall_information.suite import plan


@pytest.mark.parametrize("mode", MODES)
def test_walls_change_only_four_sensor_channels(mode):
    envs = [make_env("grid", mode, walls=w) for w in (None, "blind", "local")]
    try:
        obs = [env.reset(seed=7)[0] for env in envs]
        rng = np.random.default_rng(0)
        for _ in range(100):
            base, blind, local = obs
            assert blind.shape == local.shape == (7,)
            np.testing.assert_array_equal(base, blind[:3])
            np.testing.assert_array_equal(base, local[:3])
            np.testing.assert_array_equal(blind[3:], np.zeros(4))
            u = envs[2].unwrapped
            np.testing.assert_array_equal(local[3:], u.paths[u.cell])
            assert all(env.observation_space.contains(o) for env, o in zip(envs, obs))
            action = [rng.integers(4), rng.integers(2)]
            results = [env.step(action) for env in envs]
            assert all(r[1:4] == results[0][1:4] for r in results)
            obs = [r[0] for r in results]
            if results[0][2] or results[0][3]:
                assert all(r[4]["metrics"] == results[0][4]["metrics"] for r in results)
                break
    finally:
        for env in envs:
            env.close()


def test_hidden_marks_keep_wall_information():
    env = make_env("grid", "learned", "hidden", walls="local")
    try:
        env.reset(seed=7)
        obs, _, _, _, _ = env.step([0, 1])
        assert obs[2] == 0
        np.testing.assert_array_equal(obs[3:], env.unwrapped.paths[env.unwrapped.cell])
        assert env.unwrapped.marks.sum() == 1
    finally:
        env.close()


def test_random_legal_control_never_attempts_blocked_actions():
    rows = evaluate(None, "grid", "none", "normal", 3, walls="local",
                    env_seed=10000000, action_seed_base=11000000, legal_random=True)
    assert all(r["blocked_fraction"] == 0 for r in rows)
    assert [r["maze_seed"] for r in rows] == [10000000, 10000001, 10000002]


def test_wall_plan_is_balanced_and_finite(tmp_path):
    jobs = plan(tmp_path)
    assert len(jobs) == 24 and sum(j["steps"] for j in jobs) == 24_000_000
    assert len({j["out"] for j in jobs}) == 24
    for mode in MODES:
        for walls in ("blind", "local"):
            assert {j["seed"] for j in jobs if j["mode"] == mode and j["walls"] == walls} == {0, 1, 2}
