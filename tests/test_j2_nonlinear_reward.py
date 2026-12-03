from types import SimpleNamespace

import pytest

from src.envs.j2_common import FROZEN
from src.envs.j2_learning import REWARD_VERSION
from src.envs.route_preparation import LinearSample, PreparationMotion
from src.j2_checkpoint import NONLINEAR_COMPATIBLE_HASHES, source_hashes
from src.j2_historical_reward import J2HistoricalRewardEnv
from src.j2_nonlinear_reward import (
    NONLINEAR_REWARD_PARAMETERS, NONLINEAR_REWARD_VERSION, J2NonlinearRewardEnv,
    NonlinearRoutePreparation, nonlinear_efficiency,
)
from src.j2_training import _resolve_reward


@pytest.mark.parametrize(("speed", "expected"), [(-1., 0.), (0., 0.), (15., .00375), (30., .015), (35., .015)])
def test_speed_curve(speed, expected):
    assert nonlinear_efficiency(speed) == pytest.approx(expected)


def test_route_factors_and_invalid_states():
    prep = NonlinearRoutePreparation()
    assert prep.linear_factors(LinearSample(None, 0., 0)) == (1., 1.)
    assert prep.linear_factors(LinearSample(None, 0., 2)) == (.5, 1.)
    assert prep.linear_factors(LinearSample(None, 0., 5)) == (0., 1.)
    assert prep.linear_factors(LinearSample(None, 0., None)) == (0., 1.)
    for distance in (400., 800., None, -1., float("nan")):
        assert prep.linear_factors(LinearSample(None, distance, 1)) == (.75, 0.)


def test_progress_and_terminal_accounting(monkeypatch):
    prep = NonlinearRoutePreparation()
    prep.diagnostics["ego"] = {"phases": {"preparation": dict(
        preparation_zone_steps=0, unreachable_steps=0, bonus_steps=0, cumulative_bonus=0.,
    )}}
    prep.ego_plans["ego"] = None
    before = PreparationMotion(3, "E77", 1, "E77_1", 50., 5., None, .1, None)
    after = PreparationMotion(3, "E77", 1, "E77_1", 50.5, 5., None, .2, None)
    monkeypatch.setattr(prep, "_motion", lambda *args: after)
    sample = LinearSample(before, 0., 1)
    assert prep.after_linear(None, "ego", sample, None) == pytest.approx(.0075)
    assert prep.after_linear(None, "ego", sample, "Collision") == 0.
    assert prep.after_linear(None, "ego", LinearSample(before, None, 1), None) == 0.
    assert prep.step_info["ego"]["unavailable_reason"] == "unverified_distance"


def test_candidate_preserves_historical_safety_and_is_opt_in(tmp_path):
    config = FROZEN / "medium" / "Antwerp_J2_medium-s44.sumocfg"
    old = J2HistoricalRewardEnv(config, config, tmp_path)
    new = J2NonlinearRewardEnv(config, config, tmp_path)
    for key in ("following", "rear_following", "lane_change", "lane_change_weight",
                "ttc_threshold", "following_lookahead", "task", "merge", "team"):
        assert getattr(old.reward_tracker.config, key) == getattr(new.reward_tracker.config, key)
    for event in ("Arrived", "Collision", "Missed Exit", "Timeout", "Emergency Braking", "Stalled"):
        assert old.reward_tracker.terminal(event) == new.reward_tracker.terminal(event)
    assert old.termination_version == new.termination_version
    assert old.reward_parameters["stalled"] == new.reward_parameters["stalled"]
    assert new.stalled_terminate and not new.reward_tracker.config.comfort
    assert new.reward_tracker.protocol.comfort_weight == 0.
    options = SimpleNamespace()
    _resolve_reward(options)
    assert options.reward_version == REWARD_VERSION
    checkpoint = dict(reward_version=NONLINEAR_REWARD_VERSION, reward_parameters=NONLINEAR_REWARD_PARAMETERS)
    _resolve_reward(options := SimpleNamespace(), checkpoint)
    assert options.reward_version == NONLINEAR_REWARD_VERSION
    with pytest.raises(ValueError, match="Incompatible nonlinear"):
        _resolve_reward(SimpleNamespace(), {**checkpoint, "reward_parameters": {}})
    hashes = source_hashes()
    assert hashes["src/envs/route_preparation.py"] == NONLINEAR_COMPATIBLE_HASHES["src/envs/route_preparation.py"]
    # The old merge detector also paid for natural merges. Exact resume must reject it.
    from src.j2_checkpoint import _legacy_source_match
    previous = {**hashes, "src/rewards/masac.py": NONLINEAR_COMPATIBLE_HASHES["src/rewards/masac.py"]}
    assert not _legacy_source_match(hashes, previous, {"reward_version": NONLINEAR_REWARD_VERSION})
