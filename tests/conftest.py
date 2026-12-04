"""Cerrar entornos del test suite, incluidos los tests históricos que no los cierran."""
import gymnasium as gym
import pytest


@pytest.fixture(autouse=True)
def close_legacy_environments(request, monkeypatch):
    # Los tests nuevos ya usan try/finally. Evitar ventanas OpenGL históricas
    # pendientes de GC durante la inicialización posterior de PyTorch en Windows.
    if request.node.path.name != "test_env.py":
        yield
        return
    created = []
    original = gym.make

    def tracked_make(*args, **kwargs):
        env = original(*args, **kwargs)
        created.append(env)
        return env

    monkeypatch.setattr(gym, "make", tracked_make)
    try:
        yield
    finally:
        for env in reversed(created):
            env.close()
