"""Sensores alternativos y ablación de escritura sobre el ambiente existente."""
import gymnasium as gym
import numpy as np
from gymnasium import spaces


class Sensors(gym.ObservationWrapper):
    """camera: contrato original; pose_marks: propiocepción + marca actual.

    local_marks agrega las marcas vecinas y accesibilidad originales.
    Ninguna variante revela la ubicación del objetivo. Son contratos nuevos,
    no una reproducción de la implementación de Anita que aún no está disponible.
    """

    def __init__(self, env, mode="camera"):
        super().__init__(env)
        if mode not in ("camera", "pose_marks", "local_marks"):
            raise ValueError(mode)
        self.mode = mode
        if mode != "camera":
            n = env.unwrapped.n_vals if mode == "pose_marks" else 5 * env.unwrapped.n_vals + 4
            self.observation_space = spaces.Dict({
                "pose": spaces.Box(-1, 1, shape=(4,), dtype=np.float32),
                "marks": spaces.Box(0, 1, shape=(n,), dtype=np.float32),
            })

    def observation(self, obs):
        if self.mode == "camera":
            return obs
        u = self.unwrapped
        # Coordenadas continuas y orientación; no mapa, destino ni visitas.
        width = u.num_cols * u.room_size + (u.num_cols - 1) * u.gap_size
        height = u.num_rows * u.room_size + (u.num_rows - 1) * u.gap_size
        pose = np.array([2 * u.agent.pos[0] / width - 1,
                         2 * u.agent.pos[2] / height - 1,
                         np.sin(u.agent.dir), np.cos(u.agent.dir)], dtype=np.float32)
        marks = obs["marks"]
        if self.mode == "pose_marks":
            marks = marks[:u.n_vals]
        return {"pose": pose, "marks": marks.copy()}


class NoWrite(gym.ActionWrapper):
    """Bloquea escrituras de A3 en test, conservando el espacio de acciones."""

    def action(self, action):
        action = np.asarray(action).copy()
        action[1] = 0
        return action


def make_env(kwargs, sensors="camera", intervention="normal"):
    import marcas  # noqa: F401
    if intervention not in ("normal", "hidden", "random", "no_write", "current_only"):
        raise ValueError(intervention)
    kw = dict(kwargs, obs_marks_vector=True,
              mark_view="normal" if intervention in ("no_write", "current_only") else intervention)
    if intervention == "no_write" and kw["mark_mode"] != "learned":
        raise ValueError("no_write solo es válido para A3")
    if intervention == "current_only":
        if kw["mark_mode"] != "fixed":
            raise ValueError("current_only es un control para A2")
        from .current_only import CurrentCellReadout
        env = CurrentCellReadout(**kw)
    else:
        env = gym.make("MarkedMaze-v0", **kw)
    if intervention == "no_write":
        env = NoWrite(env)
    return Sensors(env, sensors)
