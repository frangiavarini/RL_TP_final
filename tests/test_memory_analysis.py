"""Los pasos y episodios tienen denominadores distintos; no confundirlos."""
import pytest
from experiments.memory_diagnostics.analyze import write_context
from experiments.memory_diagnostics.suite import train_jobs


def test_episode_mean_does_not_overweight_long_episodes():
    rows = [{"episode": "0", "value": "1"}] + [{"episode": "1", "value": "0"}] * 9
    result = write_context(rows, lambda row: True)
    assert result["write_fraction_steps"] == pytest.approx(.1)
    assert result["write_fraction_episode_mean"] == pytest.approx(.5)


def test_pilot_is_bounded_and_entropy_has_a_matched_control(tmp_path):
    jobs = train_jobs(tmp_path, "pilot")
    assert len(jobs) == 15
    assert sum(j["requested_train_steps"] for j in jobs) == 1_500_000
    by_name = {j["name"]: j for j in jobs}
    assert "camera_A3_goal_bit1_s0" in by_name
    assert "camera_A3_goal_bit3_s0" in by_name
    assert len({j["commands"][0][j["commands"][0].index("--out")+1] for j in jobs}) == 15
