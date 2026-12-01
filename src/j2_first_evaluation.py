"""Enrich an existing First evaluation and optionally replay eligible physical events."""

import argparse
from collections import Counter
from functools import lru_cache
from pathlib import Path

from src.envs.j2_common import EGO_ROUTE, FROZEN_NET
from src.envs.route_lane_plan import RouteLaneNetwork
from src.experiment_tracking import sha256
from src.j2_implicit_reward import SplitDistance
from src.j2_counterfactual import normalize_ids, read_jsonl, run_pair
from src.j2_driving_behavior import behavior_counts, describe_events, location, topology_transitions
from src.j2_lane_effectiveness import (
    VERSION, EvaluationConfig, classify, driving_folders, event_summary, load, reliable_pair, rows, write,
)


def candidate(event, requests, trace):
    owners = [l["request_id"] for l in event["request_links"] if l["relation"] == "physical_owner"]
    if len(owners) != 1:
        return None, ["ambiguous_physical_owner"]
    req = requests[owners[0]]
    frame = trace[req["decision_frame"]]
    adjacent = frame["lanes"].get("left" if req["direction"] > 0 else "right", {})
    reasons = []
    if not frame["control"]["lateral_decision_due"] or not (frame["ego"] or {}).get("settled"):
        reasons.append("not_stable_at_lateral_decision")
    if frame["control"]["physical_phase"] != "idle" or frame["control"]["request_phase"] not in ("none", "expired"):
        reasons.append("physical_movement_or_live_request_or_unknown")
    if adjacent.get("mapping_status") != "mapped" or not adjacent.get("legal_lateral_neighbor"):
        reasons.append("unverified_candidate_lane")
    return req, reasons


def frame_signature(frame, namespace):
    # Standard and counterfactual recorders have different optional evaluation-only fields.
    ego = dict(frame["ego"] or {})
    for key in ("stage", "reward_stage", "distance_to_exit_split", "time_loss_s"):
        ego.pop(key, None)
    return normalize_ids(dict(ego=ego, **{k: frame[k] for k in (
        "time", "active_step", "lanes", "vehicles", "control", "teleports", "collisions",
        "emergency_stops", "event_ids", "request_ids")}), namespace)


def match_event(pair, path, event, req, trace, summary, prefix_hash):
    """Match two executions using verified source inputs, physical prefix, owner and lateral outcome."""
    if not reliable_pair(pair):
        reasons = pair["lc_evidence"]["split_reasons"] + pair["keep_evidence"]["split_reasons"]
        for name in (("prestate_match", "treatment_match") if pair["eligible"] else ("prestate_match",)):
            if not pair[name]:
                reasons.append(name + "_failed")
        if any(not r["match"] for r in pair["repeats"].values()):
            reasons.append("repeat_mismatch")
        return None, list(dict.fromkeys(reasons))
    lc_folder, = driving_folders(path.parent / "lc")
    runtime = load(lc_folder / "manifest.json")["runtime"]
    keys = ("seed", "config_sha256", "route_sha256", "net_sha256", "binary_sha256", "step_s",
            "speed_mode", "lane_change_mode", "lane_change_request", "max_active_steps", "reward_version",
            "reward_parameters", "termination_version")
    if (any(runtime.get(k) != summary["runtime"].get(k, summary.get("evaluation_" + k)) for k in keys)
            or pair["input_prefix_sha256"] != prefix_hash
            or pair["longitudinal_policy"].get("checkpoint_sha256") != summary["checkpoint_sha256"]):
        return None, ["source_runtime_or_prefix_mismatch"]
    arm = pair["lc_outcome"]
    if not arm["request_id"] or len(arm["observed_events"]) != 1:
        return None, ["no_unique_observed_request_event_link"]
    original_ns = req["request_id"].split(":")[0]
    replay_ns = arm["request_id"].split(":")[0]
    replay_events = rows(lc_folder, "events")
    replay = next(e for e in replay_events if e["event_id"] == arm["observed_events"][0]["event_id"])
    owner = normalize_ids(arm["request_id"], replay_ns)
    if (normalize_ids(req["request_id"], original_ns) != owner
            or normalize_ids(event["event_id"], original_ns) != normalize_ids(replay["event_id"], replay_ns)
            or not any(l["relation"] == "physical_owner" and l["request_id"] == arm["request_id"]
                       for l in replay["request_links"])):
        return None, ["replayed_owner_or_event_mismatch"]
    t = req["decision_frame"]
    replay_trace = rows(lc_folder, "trajectory")
    if (pair["decision_step"] != t or pair["candidate_direction"] != req["direction"]
            or len(replay_trace) <= t or pair["decision_time"] != trace[t]["time"]
            or any(frame_signature(trace[i], original_ns) != frame_signature(replay_trace[i], replay_ns)
                   for i in range(t + 1))):
        return None, ["archived_decision_prefix_mismatch"]
    if any(event.get(k) != replay.get(k) for k in ("decision_time", "start_time", "end_time", "event_status",
               "end_reason", "unknown_reason", "source_lane", "target_lane", "first_frame", "last_frame")):
        return None, ["single_intervention_physical_outcome_differs"]
    if any(link["relation"] == "submitted_during_motion" for link in event["request_links"]):
        return None, ["additional_submission_during_original_event"]
    for i in range(t + 1, event["last_frame"] + 1):
        a, b = trace[i]["ego"] or {}, replay_trace[i]["ego"] or {}
        lateral_keys = ("road", "lane_id", "settled", "lateral_position_m", "lateral_speed_mps")
        if any(a.get(k) != b.get(k) for k in lateral_keys):
            return None, ["single_intervention_lateral_path_differs"]
    branches = {side: load(path.parent / side / "branch.json.gz") for side in ("lc", "keep")}
    if branches["lc"]["decisions"][0]["proposal"] != trace[t]["action"]["raw"]:
        return None, ["source_actor_proposal_mismatch"]
    result = classify(replay, EvaluationConfig(), pair, {s: b["trace"] for s, b in branches.items()})
    return result, []


@lru_cache(maxsize=1)
def frozen_split_geometry(net_hash):
    if sha256(FROZEN_NET) != net_hash:
        return None
    network = RouteLaneNetwork(FROZEN_NET)
    return SplitDistance(network, network.plan(EGO_ROUTE, "passenger"))


def archived_locations(trace, prefix, net_hash):
    distances = {r["time"]: s["distance_to_exit_split"] for r in read_jsonl(prefix)
                 if (s := r.get("implicit_reward_state")) and r["time"] == s.get("time_s")}
    geometry = frozen_split_geometry(net_hash)
    result = []
    for frame in trace:
        ego = frame["ego"] or {}
        distance = distances.get(frame["time"])
        key = ego.get("route_index"), ego.get("lane_id")
        if distance is None and geometry and key in geometry.start:
            distance = geometry.remaining(*key, ego["lane_position_m"])
        result.append(location(ego, distance))
    return result


def read_episode(source):
    source = Path(source)
    folder, = driving_folders(source / "driving")
    summary = load(source / "summary.json")
    trace = rows(folder, "trajectory")
    requests = {r["request_id"]: r for r in rows(folder, "requests")}
    maneuvers = {r["maneuver_id"]: r for r in rows(folder, "maneuvers")}
    events = sorted(rows(folder, "events"), key=lambda e: e["first_frame"])
    return folder, summary, trace, requests, maneuvers, events


def case_for(source, summary, event, req):
    rt = summary["runtime"]
    return dict(pair_id=f"{summary['variant']}-{rt['seed']}-{req['decision_frame']}",
                config=rt["config"], checkpoint=summary["checkpoint"], variant=summary["variant"],
                checkpoint_environment=True, legal_actions=summary.get("evaluation_legal_actions"),
                route_sha256=rt["input_route_sha256"],
                decision_step=req["decision_frame"], direction=req["direction"],
                expected=event["source_lane"], prefix=str((source / "steps.jsonl").resolve()), repeat=True)


def summarize(records, transitions, attempts, requested, submitted):
    summary = event_summary(records)
    groups = {}
    for key in ("road", "stage", "reward_stage"):
        grouped = {}
        for row in records:
            value = row["onset"].get(key) or "Unknown"
            grouped.setdefault(value, []).append(row)
        groups[key] = {name: event_summary(group) for name, group in grouped.items()}
    return dict(requested=requested, submitted=submitted, **summary, by_onset=groups,
                behavior=behavior_counts(records, transitions),
                e76_efficiency_benefit=sum(r["onset"].get("road") == "E76" and r["efficiency_benefit"] is True
                                           for r in records),
                e76_toward_exit=sum(r["onset"].get("road") == "E76" and "TowardExit" in r["behavior"]
                                    for r in records),
                opportunity_utilization=None,
                opportunity_utilization_reason="unobserved_alternatives_at_keep_decisions",
                candidates=sum(r["candidate"] for r in records),
                reliable_completed=sum(r["reliable_completed"] for r in records),
                candidates_completed=sum(r["candidate"] and r["reliable_completed"] for r in records),
                original_event_links=sum(r.get("replay_event_id") is not None for r in records),
                attempts=len(attempts),
                successful_pairs=sum(a["success"] for a in attempts),
                failed_pairs=sum(not a["success"] for a in attempts),
                joint_task_efficiency=sum(r["task_benefit"] is True and r["efficiency_benefit"] is True for r in records),
                unknown_reasons=dict(Counter(reason for r in records if r["lane_change_type"] == "Unknown"
                                             for reason in r["unknown_reason"])))


def evaluate_episode(source, output, *, existing_pairs=(), execute=False, limit=None, binary=None):
    source, output = Path(source), Path(output)
    if limit is not None and limit < 0:
        raise ValueError("counterfactual limit must be nonnegative")
    folder, summary, trace, requests, maneuvers, events = read_episode(source)
    prefix = source / "steps.jsonl"
    prefix_hash = sha256(prefix)
    locations = archived_locations(trace, prefix, summary["runtime"]["net_sha256"])
    owner_counts = Counter(link["request_id"] for e in events for link in e["request_links"]
                           if link["relation"] == "physical_owner")
    descriptions = describe_events(events, trace, requests, maneuvers, locations)
    paired = {}
    for path in existing_pairs:
        pair = load(path)
        if (pair["input_prefix_sha256"] == prefix_hash
                and pair["longitudinal_policy"].get("checkpoint_sha256") == summary["checkpoint_sha256"]):
            key = pair["decision_step"], pair["candidate_direction"]
            if key in paired:
                raise ValueError(f"Repeated intervention for {source}, {key}")
            paired[key] = pair, path
    output.mkdir(parents=True, exist_ok=False)
    archive = output / "pairs"
    archive.mkdir()
    attempts, results = {}, []
    launched = 0
    for event, description in zip(events, descriptions, strict=True):
        req, reasons = candidate(event, requests, trace)
        eligible = not reasons
        key = (req["decision_frame"], req["direction"]) if req else None
        original = classify(event, EvaluationConfig(), maneuver=maneuvers.get(event.get("maneuver_id")))
        original.update(description, candidate=eligible, stage=description["decision"]["stage"])
        if key and execute and eligible and key not in paired and key not in attempts and (limit is None or launched < limit):
            case = case_for(source, summary, event, req)
            launched += 1
            try:
                pair = run_pair(case, archive, binary or summary["runtime"]["binary"])
            except Exception as exc:
                # Isolate a failed SUMO/replay job. Preserve its partial archive for inspection.
                attempts[key] = dict(success=False, pair_id=case["pair_id"], error_type=type(exc).__name__,
                                     error=str(exc), evidence=str(archive / case["pair_id"]))
            else:
                paired[key] = pair, archive / case["pair_id"] / "pair.json"
        if key in paired:
            pair, path = paired[key]
            attempts[key] = dict(success=reliable_pair(pair), pair_id=pair["pair_id"], evidence=str(path))
            if owner_counts[req["request_id"]] != 1:
                match, reasons = None, ["multiple_original_events_for_owner"]
            else:
                match, reasons = match_event(pair, path, event, req, trace, summary, prefix_hash)
            original.update(pair_id=pair["pair_id"], replay_event_id=None, replay_evidence=str(path),
                            original_owner_request_id=req["request_id"], replay_request_id=pair["lc_outcome"]["request_id"])
            if match:
                # Keep historical IDs, times, descriptive metrics and maneuver observations.
                fields = ("task_benefit", "task_harm", "efficiency_benefit", "safety_benefit", "is_effective",
                          "is_dangerous", "lane_change_type", "evaluation_valid", "unknown_reason", "realized_gain",
                          "route_progress_gain", "local_route_evidence", "safety_evidence", "decision_evidence",
                          "task_evidence_reason", "safety_evidence_reason")
                original.update({k: match[k] for k in fields}, replay_event_id=match["event_id"])
        elif key in attempts:
            reasons = ["pair_execution_failed"]
        elif eligible:
            reasons = ["candidate_not_attempted"]
        if reasons:
            original["unknown_reason"] = list(dict.fromkeys(reasons + [
                r for r in (event.get("unknown_reason"), "physical_completion_unverified"
                            if not original["reliable_completed"] else None) if r]))
        results.append(original)
    by_time = {f["time"]: pos for f, pos in zip(trace, locations)}
    for segment in rows(folder, "unattributed"):
        result = classify(segment, EvaluationConfig())
        results.append(dict(result, behavior=[], candidate=False, decision=None, completion=None,
                            onset=by_time[segment["start_time"]], unknown_reason=[segment["unknown_reason"]]))
    transitions = topology_transitions(trace)
    data = dict(classification_version=VERSION, variant=summary["variant"], seed=summary["evaluation_seed"],
                checkpoint_sha256=summary["checkpoint_sha256"], input_prefix_sha256=prefix_hash,
                source=str(source), events=results, transitions=transitions, attempts=list(attempts.values()))
    data["summary"] = summarize(results, transitions, data["attempts"], summary["counts"].get("requested", 0),
                                len(requests))
    write(output / "report.json", data)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pairs", type=Path, action="append", default=[])
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    evaluate_episode(args.episode, args.output, execute=args.execute, limit=args.limit,
                     existing_pairs=[p for root in args.pairs for p in root.rglob("pair.json")])


if __name__ == "__main__":
    main()
