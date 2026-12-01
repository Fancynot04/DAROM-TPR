from src.j2_driving_behavior import location, topology_transitions
from src.j2_first_evaluation import candidate, summarize


def test_road_and_reward_stages_are_independent():
    for d, phase in [(960., "Efficiency"), (959.99, "Transition"), (480.01, "Transition"), (480., "RoutePriority")]:
        row = location(dict(road="E76", min_lane_changes_required=1), d)
        assert (row["stage"], row["reward_stage"], row["distance_to_exit_split"]) == ("Weaving", phase, d)
    assert location(dict(road=":J104_0"), 600)["stage"] is None
    assert location(dict(road="D3"))["reward_stage"] is None


def test_natural_merge_needs_the_actual_lane_connection():
    link = dict(target="E76_0", via=":J104_0_0", internal_lanes=[":J104_0_0"])
    def frame(t, road, lane):
        return dict(time=t, ego=dict(road=road, lane_id=lane), teleports=[],
                    lanes={"current": {"forward_links": [link]}})
    frames = [frame(0, "E75", "E75_0"), frame(.1, ":J104_0", ":J104_0_0"), frame(.2, "E76", "E76_0")]
    assert topology_transitions(frames)[0]["behavior"] == ["TopologyTransition", "NaturalMerge"]
    frames[1]["teleports"] = ["ego"]
    assert topology_transitions(frames) == []
    frames[1] = frame(.1, ":J104_0", ":J104_0_3")
    assert topology_transitions(frames) == []


def test_live_or_moving_requests_remain_ineligible():
    req = dict(direction=-1, decision_frame=0)
    frame = dict(ego={"settled": False}, control={"lateral_decision_due": True, "physical_phase": "moving",
                 "request_phase": "live"}, lanes={"right": {"mapping_status": "mapped", "legal_lateral_neighbor": True}})
    _, reasons = candidate({"request_links": [{"relation": "physical_owner", "request_id": "r"}]}, {"r": req}, [frame])
    assert set(reasons) == {"not_stable_at_lateral_decision", "physical_movement_or_live_request_or_unknown"}
    result = summarize([], [], [], 0, 0)
    assert result["effective_rate"]["rate"] is None and result["coverage"]["rate"] is None
