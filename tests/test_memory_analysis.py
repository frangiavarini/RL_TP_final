"""Los pasos y episodios tienen denominadores distintos; no confundirlos."""
import pytest
from experiments.memory_diagnostics.analyze import write_context
from experiments.memory_diagnostics.suite import train_jobs
from experiments.memory_diagnostics.compare import paired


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


def test_long_entropy_diagnostic_is_only_two_matched_runs(tmp_path):
    jobs = train_jobs(tmp_path, "bit_entropy")
    assert len(jobs) == 2
    assert sum(j["requested_train_steps"] for j in jobs) == 4_000_000
    assert {j["name"] for j in jobs} == {"camera_A3_goal_bit1_s0", "camera_A3_goal_bit3_s0"}


def test_pairing_matches_seed_not_row_order(tmp_path):
    header = "seed,action_seed,success,steps,revisit_frac,return_base\n"
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    a.write_text(header + "1,11,1,10,0.1,1\n2,12,0,300,0.5,0\n")
    b.write_text(header + "2,12,1,40,0.2,1\n1,11,1,12,0.1,1\n")
    result = paired(a, b)
    assert result["success_gained"] == 1
    assert result["success_lost"] == 0
    assert result["steps"]["mean_delta"] == -129
    assert result["steps_common_success"]["n"] == 1
    assert result["steps_common_success"]["mean_delta"] == 2
    b.write_text(header + "3,13,1,40,0.2,1\n1,11,1,12,0.1,1\n")
    with pytest.raises(ValueError):
        paired(a, b)
