"""Extract comparable per-episode BC evaluation metrics from factual native or executor traces."""
import argparse
import gzip
import json
from pathlib import Path

from src.envs.j2_common import EGO_ROUTE
from src.envs.route_lane_plan import RouteLaneNetwork
from src.rewards.masac import e75_merge_in_progress
from src.j2_bc_expert import TERMINALS
from src.j2_bc_observed_changes import observed_changes
from src.j2_implicit_reward import SplitDistance, route_weight


def native_return(frames, reason, geometry, gamma=.999, *, pre_action_terminal=False):
    total = uncertainty = 0.
    merged = False
    pending_merge = False
    for step, (frame, successor) in enumerate(zip(frames, frames[1:])):
        ego = frame["ego"]
        speed = ego["speed_mps"]
        remaining = geometry.remaining(ego["route_index"], ego["lane_id"], ego["lane_position_m"])
        front = frame["lanes"]["current"]["front"]
        exact_ttc = "reward_front_ttc_s" in frame
        if not exact_ttc and front and front[0]["ttc_status"] == "unavailable":
            raise ValueError("Missing native leader kinematics")
        ttc = frame["reward_front_ttc_s"] if exact_ttc else front[0]["ttc_s"] if front else None
        risk = max(0., 1. - ttc/3.) if ttc is not None else 0.
        # Native samples look ahead 100 m; reward looks ahead 120 m.
        unseen = 0.
        if not exact_ttc and front is None:
            unseen = 1.
        elif not exact_ttc and not front and speed > 0:
            unseen = max(0., 1. - 100. / (3 * speed))
        post = successor["ego"]
        pending_merge = post is not None and e75_merge_in_progress(ego["lane_id"], post["lane_id"], pending_merge)
        merge = not merged and pending_merge and post["merge_lateral_clearance"]
        merged |= merge
        reward = (.03 * min(1., speed/30.)**2 - .015 * route_weight(remaining) * ego["min_lane_changes_required"]
                  - .05 * risk + float(merge))
        if step == len(frames)-2 and not pre_action_terminal:
            reward += TERMINALS[reason]
        total += gamma**step * reward
        uncertainty += gamma**step * .05 * unseen
    if pre_action_terminal:
        total += gamma ** (len(frames) - 1) * TERMINALS[reason]
    return total, uncertainty


def episode_metrics(episode, geometry):
    summary = json.loads((episode/"summary.json").read_text())
    runtime = summary["runtime"]
    passive = "mode" in summary
    if passive:
        source = episode/"trajectory.jsonl.gz"
    else:
        source, = (episode/"driving").glob("episode-*/trajectory.jsonl.gz")
    with gzip.open(source, "rt") as stream:
        frames = [json.loads(line) for line in stream]
    risk_steps = braking = positive = zero = 0
    for pre, post in zip(frames, frames[1:]):
        if not pre["ego"] or not post["ego"]:
            continue
        leaders = pre["lanes"]["current"]["front"]
        if not leaders or leaders[0]["ttc_s"] is None or leaders[0]["ttc_s"] >= 3.:
            continue
        change = post["ego"]["speed_mps"]-pre["ego"]["speed_mps"]
        risk_steps += 1
        braking += change <= -.2 + 1e-8  # realized acceleration <= -2 m/s²
        positive += change > 1e-8
        zero += abs(change) <= 1e-8
    if passive:
        discounted, uncertainty = native_return(frames, summary["terminal_reason"], geometry,
                                                pre_action_terminal=summary.get("pre_action_terminal", False))
        e75 = summary["road_speeds"].get("E75", [None,0])[1] * .1
    else:
        discounted, uncertainty = summary["discounted_return"], 0.
        e75 = summary["e75_steps"] * .1
    return dict(seed=summary["seed"], controller=summary.get("mode",summary.get("controller")),
                route=runtime["input_route_sha256"], config=runtime["config_sha256"],
                mode=[runtime["speed_mode"], runtime["lane_mode"] if passive else runtime["lane_change_mode"]],
                reason=summary["terminal_reason"], mean_speed=summary["mean_speed_mps"],
                duration=summary["duration_s"], e75=e75, discounted=discounted, return_bound=uncertainty,
                illegal_before=None if passive else summary["counts"].get("before_static_illegal",0),
                illegal_after=None if passive else summary["counts"].get("after_static_illegal",0),
                lateral_decisions=None if passive else summary["lateral_decisions"],
                requests=None if passive else {k: summary["counts"].get(k, 0) for k in
                                               ("requested", "submitted", "rejected", "deduplicated", "overwritten")},
                accel_limited=None if passive else summary["diagnostics"]["limited_accel_steps"],
                overtakes=(sum(bool(m["passed"]) for m in summary["maneuvers"]) if passive else summary["overtakes"]),
                risk_steps=risk_steps, critical_response=braking, accelerated=positive, unchanged=zero,
                **observed_changes(frames))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--network", type=Path, required=True)
    parser.add_argument("episodes", nargs="+", type=Path)
    args = parser.parse_args()
    network = RouteLaneNetwork(args.network)
    geometry = SplitDistance(network, network.plan(EGO_ROUTE, "passenger"))
    for episode in args.episodes:
        print(json.dumps(episode_metrics(episode, geometry)))
