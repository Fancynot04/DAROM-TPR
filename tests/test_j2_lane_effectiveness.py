from copy import deepcopy

import pytest

from src.j2_lane_effectiveness import (
    EvaluationConfig, aggregate_episodes, classify, event_summary, same_lane_ttc,
)


def frame(t, *, collision=False, ttc=None, adjacent=False, gap=10):
    ego = dict(lane_id="E77_0", merge_completed=True)
    neighbor = dict(vehicle_id="other", net_gap_m=gap, ttc_s=ttc,
                    ttc_status="valid" if ttc is not None else "not_closing")
    return dict(time=t, ego=ego, collisions=["ego"] if collision else [], emergency_stops=[], teleports=[],
                lanes={"current": dict(front=[neighbor], rear=[])},
                vehicles={"other": {"lane_id": "E77_1" if adjacent else "E77_0"}})


def evidence(reasons=("Arrived", "Arrived"), *, gain=20, status="completed", unknown=None):
    outcomes = [dict(terminal=reason and dict(reason=reason, effective_time=1.), event_id="e",
                     observed_events=[dict(event_id="e")], request_id="r") for reason in reasons]
    pair = dict(pair_id="p", eligible=True, prestate_match=True, treatment_match=True,
                windows=[dict(horizon=30, counterfactual_gain=gain, route_progress_gain=gain,
                              evaluation_valid=gain is not None)],
                lc_outcome=outcomes[0], keep_outcome=outcomes[1])
    traces = {side: [frame(0), frame(.1), frame(.2), frame(.3), frame(1, collision=reason == "Collision")]
              for side, reason in zip(("lc", "keep"), reasons)}
    event = dict(event_id="e", request_ids=["r"], event_status=status, unknown_reason=unknown, start_time=.1,
                 route_change=dict(before=1, after=0, same_edge_completed_delta=-1))
    return event, pair, traces


@pytest.mark.parametrize(("reasons", "gain", "category"), [
    (("Arrived", "Arrived"), 20, "DLC"),
    (("Arrived", "Arrived"), 0, "Ineffective"),
    (("Arrived", "Arrived"), 5, "Ineffective"),
    (("Arrived", "Arrived"), -20, "Ineffective"),
    (("Arrived", "Arrived"), None, "Unknown"),
    (("Arrived", "Missed Exit"), None, "MLC"),
    (("Arrived", "Collision"), 80, "MLC"),
    (("Collision", "Collision"), None, "Unknown"),
    (("Collision", "Arrived"), 20, "Dangerous"),
    (("Missed Exit", "Arrived"), 20, "Ineffective"),
])
def test_main_priority_and_window_rules(reasons, gain, category):
    event, pair, traces = evidence(reasons, gain=gain)
    row = classify(event, EvaluationConfig(), pair, traces)
    assert row["lane_change_type"] == category
    assert row["is_effective"] == (None if category == "Unknown" else category in ("DLC", "MLC", "SLC"))
    assert row["topology_task_gain"] == 1
    if reasons == ("Collision", "Collision"):
        assert row["is_dangerous"] is None


def test_completed_safety_contribution_with_equal_task_endpoints():
    # Both are observed to route completion, but KEEP has one native stop
    # marker (supplied separately from its task terminal for this fixture).
    event, pair, traces = evidence()
    traces["keep"][2]["emergency_stops"] = ["ego"]
    row = classify(event, EvaluationConfig(), pair, traces)
    assert row["lane_change_type"] == "SLC"
    assert row["task_benefit"] is False
    assert row["safety_benefit"] is True


def test_unfinished_hazard_included_but_completion_denominator_excludes_it():
    event, pair, traces = evidence(("Collision", "Arrived"), status="unfinished",
                                   unknown="missing_or_teleported_ego_sample", gain=None)
    row = classify(event, EvaluationConfig(), pair, traces)
    assert row["lane_change_type"] == "Dangerous"
    assert not row["is_effective"]
    summary = event_summary([row])
    assert summary["primary"]["Dangerous"] == 1
    assert summary["completed"] == 0
    assert summary["effective_rate"]["rate"] is None


def test_different_maneuvers_and_pair_ids_are_never_inherited():
    event, pair, traces = evidence()
    event["event_id"] = "different"
    row = classify(event, EvaluationConfig(), pair, traces,
                   {"event_ids": ["e", "return"], "status": "Passed and Returned"})
    assert row["lane_change_type"] == "Unknown"
    assert row["realized_gain"] is None
    assert row["maneuver_contribution"] is None
    pair["prestate_match"] = False
    assert classify(event, EvaluationConfig(), pair, traces)["decision_evidence"] is None


def test_multitag_event_counts_once_and_cannot_be_double_counted_by_return():
    event, pair, traces = evidence(("Arrived", "Missed Exit"))
    row = classify(event, EvaluationConfig(), pair, traces,
                   {"event_ids": ["e", "return"], "status": "Passed and Returned"})
    assert row["task_benefit"] and row["efficiency_benefit"] and row["maneuver_contribution"]
    ret = classify(dict(event, event_id="return"), EvaluationConfig(),
                   maneuver={"event_ids": ["e", "return"], "status": "Passed and Returned"})
    counts = event_summary([row, ret])
    assert counts["completed"] == 2 and counts["effective"] == 1
    assert counts["coverage"]["rate"] == .5
    assert ret["maneuver_contribution"] and ret["realized_gain"] is None
    assert ret["lane_change_type"] == "Unknown"


def test_projection_and_provisional_exposure_do_not_confirm_danger():
    assert same_lane_ttc(frame(0, ttc=0, gap=-1)) == (True, None, 1)
    assert same_lane_ttc(frame(0, ttc=.1, adjacent=True)) == (True, None, 1)
    event, pair, traces = evidence()
    traces["lc"][1:4] = [frame(t, ttc=1.3) for t in (.1, .2, .3)]
    strict = classify(event, EvaluationConfig(conflict_ttc_s=.75), pair, traces)
    candidate = classify(event, EvaluationConfig(), pair, traces)
    assert strict["lane_change_type"] == "DLC"
    assert candidate["safety_evidence"]["candidate"] == "risk_increase"
    assert candidate["is_dangerous"] is None
    assert candidate["lane_change_type"] == "Unknown"


def test_unresolved_route_blocks_primary_dlc_but_keeps_efficiency_flag():
    event, pair, traces = evidence((None, None))
    traces = {side: [frame(i * .1) for i in range(301)] for side in traces}
    row = classify(event, EvaluationConfig(), deepcopy(pair), traces)
    assert row["task_benefit"] is None and row["efficiency_benefit"]
    assert row["lane_change_type"] == "Unknown"
    assert "local_route_state_unverified" in row["unknown_reason"]


@pytest.mark.parametrize(("gain", "lc_needed", "lc_forward", "keep_needed", "expected"), [
    (20, 0, True, 0, "DLC"),
    (0, 0, True, 0, "Ineffective"),
    (5, 0, True, 0, "Ineffective"),
    (-20, 2, False, 0, "Ineffective"),
    (20, 2, False, 0, "Unknown"),
    (20, 1, True, 0, "Unknown"),
    (-20, 0, True, 1, "Unknown"),
    (20, 0, True, 1, "DLC"),
    (None, 0, True, 0, "Unknown"),
])
def test_local_route_classification_without_terminal(gain, lc_needed, lc_forward, keep_needed, expected):
    event, pair, traces = evidence((None, None), gain=gain)
    for side, needed, forward in (("lc", lc_needed, lc_forward), ("keep", keep_needed, True)):
        traces[side] = [frame(i * .1) for i in range(301)]
        end = traces[side][-1]
        end["ego"].update(road="E77", route_index=3, settled=True,
                          min_lane_changes_required=needed, forward_route_lane=forward)
        end["control"] = {"physical_phase": "idle"}
    row = classify(event, EvaluationConfig(), pair, traces)
    assert row["lane_change_type"] == expected
    assert row["task_benefit"] is None and row["task_harm"] is None
    if gain == 20 and lc_needed > keep_needed:
        assert row["efficiency_benefit"] is True
        assert "local_route_burden_higher" in row["unknown_reason"]


def test_local_route_proof_does_not_override_an_unmatched_terminal():
    event, pair, traces = evidence(("Missed Exit", None))
    traces = {side: [frame(i * .1) for i in range(301)] for side in traces}
    row = classify(event, EvaluationConfig(), pair, traces)
    assert row["lane_change_type"] == "Unknown"
    assert row["unknown_reason"] == ["unmatched_task_terminal"]


def test_success_without_lane_changes_has_na_coverage():
    e = dict(terminal_reason="Arrived", terminal_known=True, merge_completed=True, collision=False,
             emergency_stop=False, min_same_lane_ttc_s=None, arrived_without_active_lane_change=True,
             arrived_after_return_to_lane_zero=False, travel_time_s=5., active_time_s=5., mean_speed_mps=20.,
             stopped_time_s=0., time_loss_last_observed_s=.5)
    result = aggregate_episodes([e], [])
    assert result["task"]["d3_arrival"]["rate"] == 1.
    assert result["task"]["arrived_without_active_lane_change"] == 1
    assert result["effective_lane_changes"]["confirmed_effective_rate"]["rate"] is None
    assert result["efficiency"]["failed"]["travel_time_s"]["n"] == 0
