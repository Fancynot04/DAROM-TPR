from types import SimpleNamespace

import numpy as np
import pytest

from src.agents.j2_replay import DecisionFrame, J2Replay, Transition
from src.agents.j2_sac import J2SAC
from src.envs.j2_learning import J2Collector, REWARD_VERSION, TERMINATION_VERSION
from src.envs.j2_observation import J2ObservationSnapshot
from src.j2_checkpoint import (
    PRE_NONLINEAR_REWARD_HASHES, TRAFFIC_STRATEGY, evaluation_payload, resume_payload, source_hashes, validate_resume,
)
from src.j2_historical_reward import HISTORICAL_ENTRY_HASHES
from src.j2_nonlinear_reward import NONLINEAR_COMPATIBLE_HASHES
from src.j2_r0 import PRE_R0_ENTRY_HASHES, R0Parameters, R0Rewards, R0_VERSION, components
from src.j2_training import _resolve_reward


@pytest.mark.parametrize(("event", "reward"), [
    ("Arrived", 50), ("Collision", -500), ("Missed Exit", -400),
    ("Emergency Braking", -400), ("Timeout", -400),
])
def test_r0_terminal_rewards_follow_native_outcome(event, reward):
    tracker = R0Rewards(R0Parameters(.5))
    assert tracker.terminal(event) == reward
    with pytest.raises(KeyError):
        tracker.terminal("Stalled")


@pytest.mark.parametrize("bad", [0, -1, True, float("inf"), float("nan")])
def test_invalid_time_cost(bad):
    with pytest.raises(ValueError, match="time cost"):
        R0Parameters(bad)


def test_merge_e75_requires_direct_crossing_and_clearance():
    lane, lat = "E75_0", 1.1
    vehicle = SimpleNamespace(getLaneID=lambda _: lane, getWidth=lambda _: 1.9,
                              getLateralLanePosition=lambda _: lat)
    conn = SimpleNamespace(vehicle=vehicle, lane=SimpleNamespace(getWidth=lambda _: 3.2))
    executor = SimpleNamespace(reward_change=None, motion_event_id=None)
    tracker = R0Rewards(R0Parameters(.5))

    def step(destination, present=True):
        nonlocal lane
        tracker.before_step(conn, "ego", None, execution=executor)
        lane = destination
        return tracker.after_step(conn, "ego", present, True, execution=executor)

    assert components(step("E75_1")) == dict(task=0, time=-.05, total=-.05)
    lat = .6
    paid = components(step("E75_1"))
    assert paid == dict(task=5, time=-.05, total=4.95)
    assert components(step("E76_0")) == dict(task=0, time=-.05, total=-.05)
    assert tracker.settle_merge("ego", "Arrived") == 0
    tracker.reset(("ego",))
    assert components(step("E75_0", False)) == dict(task=0, time=-.05, total=-.05)
    assert components(step(":J104_0_0"))["task"] == 0
    assert components(step("E76_0"))["task"] == 0
    assert tracker.settle_team({"ego": "Arrived"}) == 0


def test_same_reward_parameters_for_both_actors_and_legacy_defaults():
    saved = dict(reward_version=R0_VERSION, reward_parameters=dict(time_cost_per_second=.3))
    for variant in ("A", "B"):
        args = SimpleNamespace(variant=variant)
        _resolve_reward(args, saved)
        assert args.r0_parameters == R0Parameters(.3)
    old = SimpleNamespace()
    _resolve_reward(old, {"version": 1})
    assert old.r0_parameters is None
    with pytest.raises(ValueError, match="requires --time-cost"):
        _resolve_reward(SimpleNamespace(reward_version=R0_VERSION))
    with pytest.raises(ValueError, match="only supported"):
        _resolve_reward(SimpleNamespace(time_cost_per_second=.5))


@pytest.mark.parametrize("variant", ["A", "B"])
def test_reward_checkpoint_rejects_cross_version_and_cost(variant):
    trainer = J2SAC(variant)
    runtime = dict(reward_version=R0_VERSION, reward_parameters=dict(time_cost_per_second=.5))
    weights = evaluation_payload(trainer, {"steps": 1}, runtime, 42)
    keys = ("variant", "sac", "observation", "train_seed", "reward_version", "termination_version", "reward_parameters")
    contract = {key: weights[key] for key in keys}
    contract["traffic"] = {"strategy": TRAFFIC_STRATEGY, "seed": 42, "config_seed": 44001}
    replay = J2Replay(trainer.config.replay_capacity, 42)
    obs = J2ObservationSnapshot(0, 0., 0, np.zeros(139), np.zeros(98))
    replay.add(Transition(DecisionFrame(obs, True), np.zeros(2), -400.05, None, terminated=True))
    progress = dict(steps=1, episodes=1, replay_size=1, warmup_steps=1, next_resume_step=2, next_eval_checkpoint_step=2)
    env = SimpleNamespace(observation_snapshot=lambda: None, terminations={"ego": True},
                          terminal_reasons={"ego": "Timeout"})
    collector = SimpleNamespace(env=env, pending=None)
    state = resume_payload(trainer, replay, progress, contract, runtime, np.random.default_rng(42), "cpu", collector)
    validate_resume(state, contract)
    assert state["reward_parameters"] == {"time_cost_per_second": .5}
    with pytest.raises(ValueError, match="reward_parameters"):
        validate_resume(state, {**contract, "reward_parameters": {"time_cost_per_second": .3}})
    legacy = {key: value for key, value in contract.items() if key != "reward_parameters"}
    legacy["reward_version"] = REWARD_VERSION
    with pytest.raises(ValueError, match="reward_version"):
        validate_resume(state, legacy)
    old_state = {key: value for key, value in state.items() if key != "reward_parameters"}
    old_state.update(reward_version=REWARD_VERSION, contract=legacy)
    with pytest.raises(ValueError, match="reward_version"):
        validate_resume(old_state, contract)
    # Legacy-only migration accepts exactly the reviewed predecessor with other hashes intact.
    legacy["source_hashes"] = {**source_hashes(), **NONLINEAR_COMPATIBLE_HASHES}
    for entries in (HISTORICAL_ENTRY_HASHES, PRE_R0_ENTRY_HASHES):
        prior = {**legacy, "source_hashes": {**legacy["source_hashes"], **PRE_NONLINEAR_REWARD_HASHES, **entries}}
        old_state["contract"] = prior
        validate_resume(old_state, legacy)
    with pytest.raises(ValueError, match="source_hashes"):
        validate_resume(old_state, {**legacy, "source_hashes": {**legacy["source_hashes"], "other": "changed"}})


def test_pre_action_terminal_only_pays_the_previous_transition_time():
    obs = J2ObservationSnapshot(1, 5., 0, np.zeros(139), np.zeros(98))
    env = SimpleNamespace(observation_snapshot=lambda: obs,
                          step=lambda _: ({}, {"ego": -400.}, {"ego": True}, {"ego": False},
                                          {"ego": {"pre_step_terminal": True, "simulation_time": 5.1,
                                                   "lateral_control_intent": None}}))
    collector = J2Collector(env)
    frame = DecisionFrame(obs, False)
    collector.pending = Transition(frame, np.zeros(2), -.05, frame, terminated=False)
    result = collector.step(frame, [0, 0])
    assert not result.advanced and result.reward == -400.
    assert result.transitions[0].reward == -400.05
