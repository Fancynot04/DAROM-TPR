from dataclasses import asdict
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src.j2_c_rewards import (
    IMPLICIT_CONFIG,
    NEW,
    NEW_PROTOCOL,
    OPPORTUNITY,
    ORIGINAL,
    PARAMETERS,
    PERSONAL,
    PREDICTED_OPPORTUNITY,
    EfficiencyWindows,
    NewPersonalRewards,
    ObstructionPrediction,
    OriginalPersonalRewards,
    PredictedOpportunityEnv,
    efficiency_windows,
    obstruction_time,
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


@pytest.mark.parametrize("version", [NEW, ORIGINAL, OPPORTUNITY, PREDICTED_OPPORTUNITY])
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


@pytest.mark.parametrize("gap,speed,leader,limit,expected", [
    (34., 20., 20., 30., 0.),
    (40., 20., 20., 30., 1.),
    (70., 20., 20., 30., 3.5),
    (70., 20., 20., 20., None),
    (73., 20., 26., 30., None),
    (80., 31., 25., 29., 1.),
    (79., 20., 20., 30., 4.),
    (80., 20., 20., 30., 4.5),
    (94., 20., 20., 30., 5.),
    (97., 20., 20., 30., None),
])
def test_obstruction_prediction(gap, speed, leader, limit, expected):
    assert obstruction_time(gap, speed, leader, limit) == expected


def test_forecast_parameters_and_speed_reference_are_independent():
    assert obstruction_time(70., 20., 20., 30., ObstructionPrediction(horizon_s=2.)) is None
    assert obstruction_time(97., 20., 20., 30., ObstructionPrediction(horizon_s=6.)) == 5.5
    assert obstruction_time(40., 20., 20., 30., ObstructionPrediction(target_speed_mps=20.)) is None
    with pytest.raises(ValueError):
        ObstructionPrediction(step_s=0.)
    protocol = PredictedOpportunityEnv.protocol
    assert protocol.efficiency_reference_speed_mps == 30.
    assert protocol.efficiency_weight == REWARD_PROTOCOL.efficiency_weight == .01
    assert protocol.merge_reward == REWARD_PROTOCOL.merge_reward


def test_prediction_only_changes_the_near_gap_gate():
    ego = dict(road="E76", lane=0, lane_id="E76_0", speed_mps=20.,
               settled=True, route_index=3, lane_position_m=30.)
    lead = dict(id="lead", lane_id="E76_0", speed_mps=20.)
    target = dict(index=1, lane_id="E76_1", legal_lateral_neighbor=True, front=[], rear=[])
    frame = dict(ego=ego, vehicles={"lead": lead}, lanes={
        "current": {"front": [{"vehicle_id": "lead", "net_gap_m": 60.}]},
        "left": target, "right": {"legal_lateral_neighbor": False},
    })
    geometry = Mock()
    geometry.remaining.return_value = 500.
    predict = lambda gap, speed, lead_speed: obstruction_time(gap, speed, lead_speed, 30.)
    assert efficiency_windows(frame, geometry) == set()
    assert efficiency_windows(frame, geometry, obstruction=predict) == {("E76", 0, 1, "lead")}
    frame["vehicles"]["rear"] = dict(id="rear", lane_id="E76_1", speed_mps=25.)
    target["rear"] = [{"vehicle_id": "rear", "net_gap_m": 8.}]
    assert efficiency_windows(frame, geometry, obstruction=predict) == set()
    target["rear"] = []
    geometry.remaining.return_value = 50.
    assert efficiency_windows(frame, geometry, obstruction=predict) == set()
    geometry.remaining.return_value = 500.
    lead["speed_mps"] = 26.
    assert efficiency_windows(frame, geometry, obstruction=predict) == set()


def test_priority_candidate_parameters_and_one_time_payment():
    params = PARAMETERS[PREDICTED_OPPORTUNITY]
    assert params["obstruction_prediction"]["horizon_s"] == 5.
    assert params["missed_window_cost"] == 1.
    assert PredictedOpportunityEnv.OBS_FORWARD_RADIUS_M == 120.
    assert PredictedOpportunityEnv.OBS_RADIUS_M == 50.
    assert PredictedOpportunityEnv.PRIORITIZE_OWN_LANE_LEADER
    window = EfficiencyWindows(missed_window_cost=params["missed_window_cost"])
    key = ("E76", 0, 1, "leader")
    for _ in range(5):
        assert window.update({key}, set(), 0) == 0.
    assert window.update(set(), set(), 0) == -1.
    assert window.update(set(), set(), 0) == 0.
    assert window.counts == {"confirmed": 1, "missed": 1}
