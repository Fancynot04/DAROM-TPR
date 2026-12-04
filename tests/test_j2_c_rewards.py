from dataclasses import asdict
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src.j2_c_rewards import (
    EfficiencyWindows, IMPLICIT_CONFIG, NEW, NEW_PROTOCOL, OPPORTUNITY, ORIGINAL, PARAMETERS, PERSONAL, NewPersonalRewards, OriginalPersonalRewards,
)
from src.j2_historical_reward import REWARD_PROTOCOL
from src.j2_training import _resolve_reward


def test_c5cc6f_reward_terms_and_endpoints():
    tracker = NewPersonalRewards(IMPLICIT_CONFIG, NEW_PROTOCOL)
    tracker.reset(["ego"])
    assert tracker.efficiency_reward(15.) == pytest.approx(.0075)
    assert tracker.efficiency_reward(45.) == .03
    assert tracker.protocol.merge_reward == 1.
    for reason in ("Arrived", "Collision", "Missed Exit", "Stalled", "Timeout", "Emergency Braking"):
        assert tracker.terminal(reason) == {"Arrived": 10., "Collision": -50.}.get(reason, -40.)
    conn = Mock()
    conn.vehicle.getSpeed.side_effect = lambda v: 20. if v == "ego" else 10.
    conn.vehicle.getLeader.return_value = ("front", 13.)
    conn.vehicle.getMinGap.return_value = 2.
    conn.vehicle.getFollower.return_value = ("", -1)
    tracker.location = lambda *_: dict(distance_to_exit_split=480., remaining_lane_changes=2)
    tracker.before_step(conn, "ego", None, execution=SimpleNamespace(reward_change=None))
    v = tracker.samples["ego"][0]
    assert v["following"] == pytest.approx(-.025)
    assert v["route_preparation"] == pytest.approx(-.03)
    assert set(k for k in v if v[k]) == {"following", "efficiency", "route_preparation"}


def test_original_personal_uses_historical_safety_and_no_route_or_team():
    tracker = OriginalPersonalRewards(PERSONAL, REWARD_PROTOCOL)
    assert tracker.efficiency_reward(10.) == .005
    assert tracker.efficiency_reward(30.) == .01
    assert tracker.settle_team({"ego": "Arrived"}) == 0.
    assert tracker.terminal("Arrived") == 50. and tracker.terminal("Collision") == -500.
    assert all(not asdict(PERSONAL)[k] for k in ("team", "route_guidance", "route_preparation", "exit_retention"))
    assert tracker.config.following and tracker.config.rear_following and tracker.config.lane_change
    assert tracker.config.comfort and tracker.protocol.merge_reward == 5.
    assert tracker._following_risks(15., 20., 10.) == pytest.approx((.5, .5))


@pytest.mark.parametrize("version", [NEW, ORIGINAL, OPPORTUNITY])
def test_checkpoint_reward_identity(version):
    state = {"action_version": "j2_zero_centered_legal_v1", "reward_version": version,
             "reward_parameters": PARAMETERS[version]}
    args = SimpleNamespace()
    _resolve_reward(args, state)
    assert args.legal_actions and args.reward_version == version
    with pytest.raises(ValueError, match="Incompatible"):
        _resolve_reward(SimpleNamespace(), {**state, "reward_parameters": {}})


@pytest.mark.parametrize("length,direction,live,cost", [
    (2, 0, False, 0.), (6, 0, False, -.2), (4, 1, False, 0.), (3, 0, True, 0.),
])
def test_efficiency_window_closes_once(length, direction, live, cost):
    windows = EfficiencyWindows()
    key = ("E76", 0, 1, "slow")
    for i in range(length):
        assert windows.update({key}, {key[:3]} if live else set(), direction if i == 1 else 0) == 0.
    assert windows.update(set(), set(), 0) == cost
    assert windows.update(set(), set(), 0) == 0.
