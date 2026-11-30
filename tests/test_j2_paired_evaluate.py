import json
from pathlib import Path

import pytest

from src.j2_paired_evaluate import group_row, load_cases


def test_duplicate_traffic_is_rejected(tmp_path):
    manifest = Path(__file__).resolve().parents[1] / "conf/j2-paired-seed44.json"
    cases = load_cases(manifest)
    assert [case["tier"] for case in cases] == ["easy", "medium", "hard"]
    repeated = tmp_path / "repeated.json"
    repeated.write_text(json.dumps([cases[0], cases[0]]))
    with pytest.raises(ValueError, match="Duplicate"):
        load_cases(repeated)


def test_cutoff_and_missing_safety_have_distinct_denominators():
    row = dict(tier="easy", variant="A", training_seed=42, training_steps=10, checkpoint_sha256="a",
               reward_version="test", terminal="Arrived", travel_time_s=5, mean_speed_mps=10,
               requested=2, submitted=1, completed=1, evaluable=0, effective=0,
               effectiveness_version="test", emergency_stop=0, min_same_lane_ttc_s=None)
    result = group_row([row, dict(row, terminal="Collision", min_same_lane_ttc_s=1, mean_speed_mps=4),
                        dict(row, terminal="Budget Cutoff")])
    assert (result["eval_n"], result["complete_n"], result["arrived_n"], result["cutoff_n"]) == (3, 2, 1, 1)
    assert result["collision_rate"] == .5 and result["mean_episode_speed_mps"] == 7
    assert result["arrived_mean_travel_time_s"] == 5 and result["ttc_observed_episode_n"] == 1
    assert result["effective_rate"] is None and result["requested"] == 4
