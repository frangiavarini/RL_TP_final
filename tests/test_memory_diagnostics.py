"""Regresiones del feedback: bootstrap real y sensores/acciones de los experimentos."""
import gymnasium as gym
import numpy as np
import pytest
import torch
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv
from sb3_contrib import RecurrentPPO

from experiments.memory_diagnostics.policies import WeightedEntropy


class OneStep(gym.Env):
    observation_space = spaces.Box(-10, 10, (1,), dtype=np.float32)
    action_space = spaces.Discrete(2)

    def __init__(self, terminated, truncated):
        self.terminated, self.truncated = terminated, truncated

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return np.array([-3], dtype=np.float32), {}

    def step(self, action):
        return np.array([7], dtype=np.float32), 1.0, self.terminated, self.truncated, {}


class Capture(BaseCallback):
    def _on_step(self):
        return True

    def _on_rollout_end(self):
        self.rewards = self.model.rollout_buffer.rewards.copy()


@pytest.mark.parametrize("algo,policy", [(PPO, "MlpPolicy"), (RecurrentPPO, "MlpLstmPolicy")])
@pytest.mark.parametrize("terminal,truncated,expected", [(False, True, 7.3), (True, False, 1.0), (True, True, 1.0)])
def test_actual_rollout_bootstraps_timeout_only(algo, policy, terminal, truncated, expected):
    """r + gamma V(final_obs)=1+.9*7; nunca V(reset_obs)=-3."""
    torch.set_num_threads(1)
    env = DummyVecEnv([lambda: OneStep(terminal, truncated)])
    try:
        model = algo(policy, env, n_steps=2, batch_size=2, n_epochs=1, gamma=.9,
                     policy_kwargs={"net_arch": [8]}, seed=0)
        model.policy.predict_values = lambda obs, *a, **kw: obs[:, :1]
        callback = Capture()
        model.learn(2, callback=callback)
        np.testing.assert_allclose(callback.rewards, expected, atol=1e-6)
    finally:
        env.close()


def test_bit_entropy_preserves_move_and_log_probability():
    logits = torch.zeros((2, 5), requires_grad=True)
    standard = WeightedEntropy([3, 2], 1).proba_distribution(logits)
    weighted = WeightedEntropy([3, 2], 3).proba_distribution(logits)
    np.testing.assert_allclose(weighted.entropy().detach(), np.log(3) + 3*np.log(2), rtol=1e-6)
    actions = torch.tensor([[0, 0], [2, 1]])
    torch.testing.assert_close(standard.log_prob(actions), weighted.log_prob(actions))


@pytest.mark.parametrize("sensors,n_marks", [("pose_marks", 2), ("local_marks", 14)])
def test_sensor_contract_and_no_write(sensors, n_marks):
    from experiments.memory_diagnostics.envs import make_env
    env = make_env({"mark_mode": "learned", "max_steps": 1, "shaping": "goal"}, sensors, "no_write")
    try:
        obs, _ = env.reset(seed=42)
        assert set(obs) == {"pose", "marks"}
        assert obs["marks"].shape == (n_marks,)
        assert env.observation_space.contains(obs)
        # Un reset puede ubicar al agente junto al objetivo (p. ej. seed=42).
        # Forzamos una celda distante para aislar timeout de éxito simultáneo.
        u = env.unwrapped
        farthest = np.unravel_index(np.argmax(u.goal_dist), u.goal_dist.shape)
        x, z = u.cell_center(farthest)
        u.agent.pos = np.array([x, 0.0, z])
        u._phi_prev = u._phi()
        phi0 = env.unwrapped._phi()
        _, reward, terminal, truncated, info = env.step([0, 1])
        assert truncated and not terminal
        assert env.unwrapped.marks.sum() == 0
        assert info["reward_shaping"] == pytest.approx(.99 * env.unwrapped._phi() - phi0)
        assert reward == pytest.approx(info["reward_base"] + info["reward_shaping"])
    finally:
        env.close()


def test_a2_current_only_preserves_constant_without_revealing_history():
    from experiments.memory_diagnostics.envs import make_env
    env = make_env({"mark_mode": "fixed"}, "local_marks", "current_only")
    try:
        env.reset(seed=0)
        u = env.unwrapped
        u.marks[:] = 1  # Simular historial previo, sin modificar la geometría.
        obs, _, _, _, _ = env.step([0, 0])
        assert obs["marks"][1] == 1  # El valor actual sigue siendo 1 como al entrenar A2.
        assert np.all(obs["marks"][3:10:2] == 0)  # No revela las cuatro vecinas marcadas.
        assert u._visible_marks().sum() == 1
        assert u.marks.sum() > 1  # Se conserva el historial real para métricas.
        assert env.observation_space.contains(obs)
    finally:
        env.close()
