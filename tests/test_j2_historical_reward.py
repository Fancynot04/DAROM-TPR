from types import SimpleNamespace

import pytest

from src.envs import stalled
from src.envs.j2_common import FROZEN
from src.envs.route_preparation import DEFAULT_LINEAR_PREPARATION_SETTINGS
from src.j2_historical_reward import (
    HISTORICAL_REWARD_PARAMETERS, HISTORICAL_REWARD_VERSION, J2HistoricalRewardEnv,
)
from src.j2_training import _resolve_reward


def test_restored_personal_reward_matches_archive(tmp_path):
    config = FROZEN / "medium" / "Antwerp_J2_medium-s44.sumocfg"
    env = J2HistoricalRewardEnv(config, config, tmp_path)
    rewards = env.reward_tracker
    for event, value in (("Arrived", 50.), ("Collision", -500.), ("Missed Exit", -400.),
                         ("Timeout", -400.), ("Emergency Braking", -400.), ("Stalled", -400.)):
        assert rewards.terminal(event) == value
    assert rewards.protocol.merge_reward == 5.
    assert not rewards.protocol.merge_on_success
    assert rewards.protocol.efficiency_weight == .01
    assert rewards.protocol.efficiency_reference_speed_mps == 20.
    assert rewards.protocol.comfort_weight == .0025 and rewards.config.comfort
    assert rewards.config.route_preparation and env.route_preparation.linear
    assert DEFAULT_LINEAR_PREPARATION_SETTINGS == env.reward_parameters["route_preparation"]
    assert (rewards.config.following_lookahead, rewards.config.ttc_threshold, rewards.config.lane_change_weight) == (120., 3., .5)
    assert rewards.config.following and rewards.config.rear_following and rewards.config.lane_change
    assert rewards._following_risks(15., 10., 10.) == (0., 0.)
    assert rewards._following_risks(9., 10., 5.) == pytest.approx((.4, .4))
    assert rewards.settle_team({"ego": "Arrived"}) == 0.
    assert "time" not in rewards.empty()
    assert env.stalled_terminate and env.stalled_match_route_links
    stall = env.reward_parameters["stalled"]
    assert (stall["window_s"], stall["min_progress_m"], stall["block_grace_s"]) == (
        stalled.WINDOW_SECONDS, stalled.MIN_PROGRESS_M, stalled.BLOCK_GRACE_SECONDS)


def test_historical_checkpoint_reward_must_match_its_frozen_parameters():
    checkpoint = dict(reward_version=HISTORICAL_REWARD_VERSION, reward_parameters=HISTORICAL_REWARD_PARAMETERS)
    options = SimpleNamespace()
    _resolve_reward(options, checkpoint)
    assert options.reward_version == HISTORICAL_REWARD_VERSION
    assert options.r0_parameters is None
    with pytest.raises(ValueError, match="Incompatible historical J2 reward"):
        _resolve_reward(SimpleNamespace(), {**checkpoint, "reward_parameters": {"baseline_experiment": "other"}})
