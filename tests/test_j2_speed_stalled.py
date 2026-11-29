from types import SimpleNamespace

import pytest

from src.agents.j2_sac import J2SAC
from src.envs.j2_common import FROZEN
from src.j2_checkpoint import evaluation_payload, training_contract, validate_resume
from src.j2_lane_effectiveness import TERMINALS, aggregate_episodes
from src.j2_r0 import R0_VERSION
from src.j2_speed_stalled import J2SpeedStalledEnv, SPEED_STALLED_TERMINATION, SPEED_STALLED_VERSION
from src.j2_training import _resolve_reward


@pytest.fixture
def speed_env(tmp_path):
    config = FROZEN / "medium" / "Antwerp_J2_medium-s44.sumocfg"
    return J2SpeedStalledEnv(config, config, tmp_path)


def test_speed_saturates_and_excludes_other_shaping(speed_env):
    tracker = speed_env.reward_tracker
    execution = SimpleNamespace(reward_change=None, motion_event_id=None)
    for speed, reward in ((0., 0.), (10., .005), (20., .01), (33., .01)):
        conn = SimpleNamespace(vehicle=SimpleNamespace(getSpeed=lambda _: speed))
        tracker.before_step(conn, "ego", None, execution=execution)
        terms = tracker.after_step(conn, "ego", False, False, execution=execution)
        assert terms == {**tracker.empty(), "efficiency": reward}
    assert tracker.terminal("Stalled") == -400.
    assert tracker.terminal("Collision") == -500.
    assert tracker.terminal("Arrived") == 50.
    assert speed_env.route_preparation is None


def test_stalled_is_counted_as_a_task_failure():
    def episode(reason, arrived):
        return dict(terminal_reason=reason, terminal_known=reason in TERMINALS, merge_completed=arrived,
                    arrived_without_active_lane_change=arrived, arrived_after_return_to_lane_zero=False,
                    collision=False, emergency_stop=False, min_same_lane_ttc_s=None, travel_time_s=None,
                    active_time_s=10., mean_speed_mps=2., stopped_time_s=5., time_loss_last_observed_s=None)

    summary = aggregate_episodes([episode("Stalled", False), episode("Arrived", True)], [])
    assert summary["task"]["terminal_episodes"] == 2
    assert summary["task"]["d3_arrival"] == {"numerator": 1, "denominator": 2, "rate": .5}
    assert summary["task"]["stalled"] == {"numerator": 1, "denominator": 2, "rate": .5}
    assert summary["efficiency"]["failed"]["stopped_time_s"]["n"] == 1


def test_speed_checkpoint_does_not_reuse_r0_resume(speed_env):
    trainer = J2SAC("B")
    runtime = speed_env.j2_world.runtime
    runtime.update(reward_version=SPEED_STALLED_VERSION, termination_version=SPEED_STALLED_TERMINATION,
                   reward_parameters=speed_env.reward_parameters)
    contract = training_contract(trainer, speed_env, 42, 5000, "cpu")
    state = evaluation_payload(trainer, {"steps": 5000}, runtime, 42)
    for key in ("sac", "reward_version", "termination_version", "reward_parameters"):
        assert state[key] == contract[key]
    selected = SimpleNamespace(reward_version=None)
    _resolve_reward(selected, state)
    assert selected.reward_version == SPEED_STALLED_VERSION and selected.r0_parameters is None
    state.update(kind="resume", episode_boundary=True, contract=contract)
    with pytest.raises(ValueError, match="reward_version"):
        validate_resume(state, {**contract, "reward_version": R0_VERSION})
    assert "src/j2_speed_stalled.py" in contract["source_hashes"]


def test_speed_reward_rejects_time_penalty():
    with pytest.raises(ValueError, match="only supported with the R0"):
        _resolve_reward(SimpleNamespace(reward_version=SPEED_STALLED_VERSION, time_cost_per_second=.5))
