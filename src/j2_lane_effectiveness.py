"""Classify and summarize J2 lane changes from published evaluation evidence."""

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
import gzip
import json
from math import isfinite
from pathlib import Path
from statistics import mean
from time import perf_counter


VERSION = "j2_lane_effectiveness_v2"
TERMINALS = {"Arrived", "Missed Exit", "Timeout", "Collision", "Emergency Braking", "Stalled"}
HAZARDS = {"Collision", "Emergency Braking"}
HORIZONS = (5, 10, 15, 20, 30)


@dataclass(frozen=True)
class EvaluationConfig:
    horizon: int = 30
    min_gain_m: float = 5.
    conflict_ttc_s: float = 1.5
    excess_conflict_ticks: int = 3
    min_safety_coverage: float = .9
    safety_horizon_s: int = 30

    def __post_init__(self):
        if self.horizon not in HORIZONS or self.safety_horizon_s != 30:
            raise ValueError("Use an archived efficiency window and the fixed 30 s safety follow-up")
        if (not all(isfinite(x) and x > 0 for x in (self.min_gain_m, self.conflict_ttc_s, self.min_safety_coverage))
                or self.min_safety_coverage > 1 or type(self.excess_conflict_ticks) is not int
                or self.excess_conflict_ticks < 1):
            raise ValueError("Invalid evaluation thresholds")


def load(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def rows(folder, name):
    with gzip.open(folder / f"{name}.jsonl.gz", "rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False, ensure_ascii=False) + "\n", encoding="utf-8")


def physical_status(event):
    status = event.get("event_status")
    reason = event.get("end_reason")
    if reason in ("returned_to_source", "reversed"):
        return "Reversed" if reason == "reversed" else "Returned"
    return status.capitalize() if status else None


def terminal(branch):
    return (branch.get("terminal") or {}).get("reason")


def task_evidence(pair, traces):
    lc, keep = (terminal(pair[f"{side}_outcome"]) for side in ("lc", "keep"))
    if lc == "Arrived" and keep in TERMINALS:
        return keep != "Arrived", False, "paired_route_terminal"
    if keep == "Arrived" and lc in TERMINALS:
        return False, True, "paired_route_terminal"
    if lc in TERMINALS and keep in TERMINALS:
        return None, None, "both_failed_task"
    merged = {side: any((frame.get("ego") or {}).get("merge_completed") for frame in trace)
              for side, trace in traces.items()}
    if not merged["lc"] and merged["keep"] and lc in {"Missed Exit", "Timeout"}:
        return False, True, "paired_merge_by_terminal"
    if merged["lc"] and not merged["keep"] and keep in {"Missed Exit", "Timeout"}:
        # A pending final LC outcome could still reveal a route failure.
        return True, None, "merge_advantage_route_pending"
    return None, None, "route_outcome_pending"


def local_route_evidence(pair, traces, window):
    """Compare route obligations at the same observed horizon, without predicting arrival."""
    result = dict(task_benefit=None, task_harm=None, reason=None, endpoints={})
    if not window["evaluation_valid"]:
        return dict(result, reason="local_route_window_unavailable")
    if any(terminal(pair[f"{side}_outcome"]) for side in ("lc", "keep")):
        return dict(result, reason="unmatched_task_terminal")

    fields = ("road", "route_index", "lane", "merge_completed", "forward_route_lane",
              "min_lane_changes_required", "lane_remaining_m")
    for side in ("lc", "keep"):
        trace = traces[side]
        stop = trace[0]["time"] + window["horizon"] if trace else None
        frame = next((row for row in reversed(trace) if abs(row["time"] - stop) <= 1e-6), None)
        ego = (frame or {}).get("ego")
        result["endpoints"][side] = {key: ego.get(key) for key in fields} if ego else None
        if (not ego or not ego.get("settled") or not ego.get("road") or ego["road"].startswith(":")
                or frame.get("control", {}).get("physical_phase") != "idle"
                or frame.get("control", {}).get("uncertainty_reason")
                or type(ego.get("route_index")) is not int
                or type(ego.get("min_lane_changes_required")) is not int
                or ego["min_lane_changes_required"] < 0
                or type(ego.get("merge_completed")) is not bool
                or type(ego.get("forward_route_lane")) is not bool):
            result["reason"] = "local_route_state_unverified"
    if result["reason"]:
        return result

    lc, keep = (result["endpoints"][side] for side in ("lc", "keep"))
    if (lc["road"], lc["route_index"]) != (keep["road"], keep["route_index"]):
        return dict(result, reason="local_route_segments_differ")
    lc_needed, keep_needed = (state["min_lane_changes_required"] for state in (lc, keep))
    if (lc_needed >= keep_needed and lc["merge_completed"] <= keep["merge_completed"]
            and lc["forward_route_lane"] <= keep["forward_route_lane"]):
        result["task_benefit"] = False
    if (lc_needed <= keep_needed and lc["merge_completed"] >= keep["merge_completed"]
            and lc["forward_route_lane"]):
        result["task_harm"] = False
    if result["task_harm"] is None:
        result["reason"] = ("local_route_burden_higher" if lc_needed > keep_needed
                            else "local_route_continuation_unverified")
    elif result["task_benefit"] is None:
        result["reason"] = "possible_local_route_benefit"
    else:
        result["reason"] = "local_route_obligations_equivalent"
    return result


def same_lane_ttc(frame):
    """Evaluate current-lane readings with confirmed like-lane geometry."""
    ego = frame.get("ego")
    if not ego or not frame.get("lanes", {}).get("current"):
        return False, None, 0
    values, excluded = [], 0
    lane = frame["lanes"]["current"]
    if lane["front"] is None or lane["rear"] is None:
        return False, None, 0
    for neighbor in (*lane["front"], *lane["rear"]):
        state = frame["vehicles"].get(neighbor["vehicle_id"])
        gap = neighbor.get("net_gap_m")
        if not state or gap is None or neighbor["ttc_status"] == "unavailable":
            return False, None, excluded
        if state["lane_id"] != ego["lane_id"] or gap < 0:
            excluded += 1
            continue
        if neighbor.get("ttc_s") is not None:
            values.append(neighbor["ttc_s"])
    return True, min(values, default=None), excluded


def paired_safety(pair, traces, config):
    """Use native events for firm changes and TTC exposures for sensitivity flags."""
    end = pair["windows"][-1]
    statuses = {side: terminal(pair[f"{side}_outcome"]) for side in traces}
    tails_complete = {side: bool(trace) and (len(trace) >= config.safety_horizon_s * 10 + 1
                                           or statuses[side] in TERMINALS)
                      for side, trace in traces.items()}
    native = {}
    for side, trace in traces.items():
        hazards = [(frame["time"], name) for frame in trace
                   for name in ("collisions", "emergency_stops") if "ego" in frame.get(name, ())]
        if not hazards and statuses[side] in HAZARDS:
            hazards = [(pair[f"{side}_outcome"]["terminal"]["effective_time"], statuses[side])]
        native[side] = hazards
    # Use matching elapsed intervals, retaining the start as baseline separately.
    common = list(zip(traces["lc"][1:], traces["keep"][1:]))
    low = Counter(lc=0, keep=0)
    covered, excluded = 0, 0
    for lc, keep in common:
        a, b = same_lane_ttc(lc), same_lane_ttc(keep)
        excluded += a[2] + b[2]
        if a[0] and b[0]:
            covered += 1
            for side, value in (("lc", a[1]), ("keep", b[1])):
                low[side] += value is not None and value <= config.conflict_ttc_s
    delta = low["lc"] - low["keep"]
    coverage = covered / len(common) if common else None
    veto = any("ego" in frame.get("teleports", ()) for trace in traces.values() for frame in trace)
    candidate = None
    if covered and coverage >= config.min_safety_coverage and not veto:
        if delta >= config.excess_conflict_ticks:
            candidate = "risk_increase"
        elif delta <= -config.excess_conflict_ticks:
            candidate = "risk_reduction"
    projection = {side: end.get(f"{side}_outcome", {}).get("safety") for side in traces}
    lc_tail = [same_lane_ttc(frame) for frame in traces["lc"][len(common) + 1:]]
    lc_tail_low = sum(ok and value is not None and value <= config.conflict_ttc_s
                      for ok, value, _ in lc_tail)
    if lc_tail_low >= config.excess_conflict_ticks and candidate != "risk_increase":
        candidate = "unpaired_lc_tail_exposure"
    evidence = dict(native_hazards=native, comparable_ticks=covered, common_ticks=len(common),
                    ttc_coverage=coverage, low_ttc_ticks=dict(low), excluded_projection_observations=excluded,
                    candidate=candidate, unpaired_lc_low_ttc_ticks=lc_tail_low, projection=projection,
                    baseline_ttc_s=same_lane_ttc(traces["lc"][0])[1] if traces["lc"] else None)
    if veto:
        return None, None, "ego_teleported", evidence
    if native["lc"] and native["keep"]:
        return None, None, "both_arms_native_hazard", evidence
    if bool(native["lc"]) != bool(native["keep"]):
        hazard_side = "lc" if native["lc"] else "keep"
        other = "keep" if hazard_side == "lc" else "lc"
        if tails_complete[other] and traces[other][-1]["time"] + 1e-7 >= native[hazard_side][0][0]:
            return hazard_side == "keep", hazard_side == "lc", "unilateral_native_hazard", evidence
        return None, None, "insufficient_other_arm_safety_followup", evidence
    if not all(tails_complete.values()) or coverage is None or coverage < config.min_safety_coverage:
        return None, None, "insufficient_safety_coverage", evidence
    if candidate:
        return None, None, "surrogate_risk_requires_confirmation", evidence
    return False, False, "no_native_or_candidate_differential_in_observation", evidence


def reliable_pair(pair):
    return (all(pair.get(key) is True for key in ("eligible", "prestate_match", "treatment_match"))
            and all(row.get("match") is True for row in pair.get("repeats", {}).values()))


def classify(event, config, pair=None, traces=None, maneuver=None):
    """Labels belong to an event only after a reliable within-episode ID join."""
    evidence = dict(task=None, safety=None, efficiency=None, dangerous=None, task_harm=None)
    reasons = []
    realized, station, alternate, safety_detail = None, None, None, None
    task_reason, safety_reason, local_route = None, None, None
    status = physical_status(event)
    active_ids = []
    source_unknown = event.get("unknown_reason")
    completed = status == "Completed" and not source_unknown and bool(event.get("event_id"))
    linked = False
    decision_link_only = False
    if pair and reliable_pair(pair):
        arm = pair["lc_outcome"]
        active_ids = [row["event_id"] for row in arm["observed_events"]]
        linked = (len(active_ids) == 1 and bool(event.get("event_id")) and event["event_id"] == active_ids[0]
                  and bool(arm.get("request_id")) and arm["request_id"] in event.get("request_ids", [])
                  and (not completed or arm.get("event_id") == event["event_id"]))
        decision_link_only = not linked
        task, harm, task_reason = task_evidence(pair, traces)
        safety_benefit, danger, safety_reason, safety_detail = paired_safety(pair, traces, config)
        window = next(row for row in pair["windows"] if row["horizon"] == config.horizon)
        if task_reason == "route_outcome_pending" and completed and linked:
            local_route = local_route_evidence(pair, traces, window)
        realized = window["counterfactual_gain"] if window["evaluation_valid"] else None
        station = window.get("route_progress_gain")
        efficiency = realized > config.min_gain_m if realized is not None else None
        if efficiency and station is not None and station <= 0:
            efficiency = None
            reasons.append("speed_and_route_progress_disagree")
        alternate = dict(task_benefit=task, task_harm=harm, safety_benefit=safety_benefit,
                         is_dangerous=danger, efficiency_benefit=efficiency, realized_gain=realized)
        if linked:
            # Unilateral hazards must occur after observed physical onset to be
            # attributed even to an unfinished maneuver.
            if danger is True and safety_detail["native_hazards"]["lc"][0][0] < event["start_time"]:
                danger = None
                reasons.append("hazard_before_observed_physical_transition")
            if safety_benefit is True and safety_detail["native_hazards"]["keep"][0][0] < event["start_time"]:
                safety_benefit = None
                reasons.append("hazard_before_observed_physical_transition")
            if source_unknown not in (None, "missing_or_teleported_ego_sample"):
                danger = safety_benefit = None
                reasons.append("physical_safety_attribution_unknown")
            evidence.update(task=task if completed else None, task_harm=harm if completed else None,
                            safety=safety_benefit,
                            efficiency=efficiency if completed else None, dangerous=danger)
        else:
            reasons.append("no_unique_observed_request_event_link")
    else:
        reasons.append("pair_missing_or_invalid")

    kind = "Unknown"
    if evidence["dangerous"] is True:
        kind = "Dangerous"
    elif completed and linked and evidence["dangerous"] is False:
        route_no_harm = evidence["task_harm"] is False or (
            local_route and local_route["task_harm"] is False)
        no_task_benefit = evidence["task"] is False or (
            local_route and local_route["task_benefit"] is False)
        if evidence["task_harm"] is True:
            kind = "Ineffective"
        elif evidence["task"] is True and evidence["task_harm"] is False:
            kind = "MLC"
        elif evidence["task"] is not True:
            if evidence["safety"] is True and no_task_benefit and route_no_harm:
                kind = "SLC"
            elif evidence["safety"] is False:
                if evidence["efficiency"] is True and route_no_harm:
                    kind = "DLC"
                elif evidence["efficiency"] is False and no_task_benefit:
                    kind = "Ineffective"
    if not completed:
        reasons.append("physical_completion_unverified")
    if kind == "Unknown":
        if source_unknown:
            reasons.append(source_unknown)
        if local_route and not (local_route["task_harm"] is False and local_route["task_benefit"] is False):
            reasons.append(local_route["reason"])
        elif task_reason and task_reason != "route_outcome_pending" and evidence["task_harm"] is None:
            reasons.append(task_reason)
        if safety_reason and evidence["dangerous"] is None:
            reasons.append(safety_reason)
        if realized is None:
            reasons.append("efficiency_window_unavailable")
    route = event.get("route_change") or {}
    route_delta = route.get("same_edge_completed_delta")
    confirmed = kind in ("DLC", "MLC", "SLC")
    maneuver_contribution = None
    if maneuver and event.get("event_id") in maneuver.get("event_ids", ()):
        maneuver_contribution = maneuver["status"] in ("Passed", "Passed and Returned", "Passed without Return")
        if not maneuver_contribution:
            maneuver_contribution = None
    structured_risk = (event.get("safety") or {}).get("during") or {}
    retained = {key: event.get(key) for key in ("event_id", "request_ids", "maneuver_id", "decision_time",
                                               "start_time", "end_time", "stage", "source_lane", "target_lane",
                                               "speed_before", "speed_after", "min_ttc", "min_gap", "route_change")}
    return dict(**retained, pair_id=pair.get("pair_id") if pair else None,
                physical_status=status, event_status=event.get("event_status"), physical_end_reason=event.get("end_reason"),
                physical_unknown_reason=source_unknown, reliable_completed=completed,
                expected_gain=None, realized_gain=realized if completed and linked else None,
                evaluation_horizon=config.horizon, route_progress_gain=station if completed and linked else None,
                topology_task_gain=-route_delta if route_delta is not None else None,
                peak_deceleration=structured_risk.get("max_deceleration_mps2"),
                peak_risk={"min_ttc_s": event.get("min_ttc"), "min_gap_m": event.get("min_gap"),
                           "max_drac_mps2": structured_risk.get("max_drac_mps2")},
                lc_outcome=pair.get("lc_outcome") if pair else None, keep_outcome=pair.get("keep_outcome") if pair else None,
                safety_evidence=safety_detail, decision_evidence=alternate, decision_link_only=decision_link_only,
                local_route_evidence=local_route,
                task_evidence_reason=task_reason, safety_evidence_reason=safety_reason,
                task_benefit=evidence["task"], task_harm=evidence["task_harm"], safety_benefit=evidence["safety"],
                efficiency_benefit=evidence["efficiency"], maneuver_contribution=maneuver_contribution,
                is_dangerous=evidence["dangerous"], is_effective=True if confirmed else
                False if kind != "Unknown" or not completed else None,
                lane_change_type=kind, evaluation_valid=kind != "Unknown",
                unknown_reason=list(dict.fromkeys(reasons)) if kind == "Unknown" else None,
                evaluation_version=VERSION, evaluation_config=asdict(config))


def ratio(numerator, denominator):
    return dict(numerator=numerator, denominator=denominator,
                rate=numerator / denominator if denominator else None)


def event_summary(events):
    events = [row for row in events if row["event_id"] or row["physical_status"]]
    completed = [row for row in events if row["physical_status"] == "Completed"]
    evaluable = sum(row["evaluation_valid"] and row["reliable_completed"] for row in completed)
    effective = sum(row["is_effective"] is True and row["reliable_completed"] for row in completed)
    main = Counter(row["lane_change_type"] for row in events)
    flags = {key: dict(Counter("unknown" if row[key] is None else str(row[key]).lower() for row in events))
             for key in ("task_benefit", "safety_benefit", "efficiency_benefit",
                         "maneuver_contribution", "is_dangerous", "is_effective")}
    return dict(physical_events=len(events), completed=len(completed), evaluable=evaluable, effective=effective,
                primary={name: main[name] for name in ("DLC", "MLC", "SLC", "Ineffective", "Dangerous", "Unknown")},
                contributions=flags, physical_status=dict(Counter(row["physical_status"] for row in events)),
                incomplete_or_interrupted=sum(row["physical_status"] in
                                              ("Unfinished", "Interrupted", "Returned", "Reversed") for row in events),
                effective_rate=ratio(effective, evaluable), coverage=ratio(evaluable, len(completed)),
                confirmed_effective_rate=ratio(effective, len(completed)))


def episode_summary(folder, identified_events):
    manifest = load(folder / "manifest.json")
    trace = rows(folder, "trajectory")
    raw_events = rows(folder, "events")
    dt = manifest["runtime"]["step_s"]
    reason = manifest["terminal_reason"]
    acted = [row for row in trace if row.get("action") and row.get("step_outcome", {}).get("advanced") is True]
    present = [row["ego"] for row in trace if row["ego"]]
    speeds = [row["ego"]["speed_mps"] for row in acted if row["ego"]]
    passed_merge = any(row.get("merge_completed") is True for row in present)
    leave_zero = False
    returned_zero = False
    for event in sorted(raw_events, key=lambda item: item["start_time"]):
        if physical_status(event) != "Completed" or event.get("unknown_reason"):
            continue
        source, target = event["source_lane"], event["target_lane"]
        if source["road"] == target["road"]:
            leave_zero |= source["lane"] == 0 and target["lane"] > 0
            returned_zero |= leave_zero and source["lane"] > 0 and target["lane"] == 0
    ttc_observations = [same_lane_ttc(row) for row in trace]
    time_loss = present[-1].get("time_loss_s") if present else None
    return dict(episode=str(folder), terminal_reason=reason, terminal_known=reason in TERMINALS,
                traffic_seed=manifest["runtime"].get("seed"), merge_completed=True if passed_merge else
                False if reason in TERMINALS and present and present[0]["road"] == "O3" else None,
                arrived_without_active_lane_change=(reason == "Arrived" and manifest["requests"] == 0
                                                    and not raw_events and not manifest["unattributed_segments"]),
                arrived_after_return_to_lane_zero=reason == "Arrived" and leave_zero and returned_zero,
                collision=reason == "Collision" or any("ego" in row["collisions"] for row in trace),
                emergency_stop=reason == "Emergency Braking" or any("ego" in row["emergency_stops"] for row in trace),
                active_time_s=len(acted) * dt, travel_time_s=len(acted) * dt if reason == "Arrived" else None,
                mean_speed_mps=mean(speeds) if speeds else None,
                stopped_time_s=sum(speed <= .1 for speed in speeds) * dt if speeds else None,
                time_loss_last_observed_s=time_loss,
                time_loss_observed_through_terminal=bool(trace and trace[-1]["ego"] and reason in TERMINALS
                                                         and time_loss is not None),
                min_same_lane_ttc_s=min((value for _, value, _ in ttc_observations if value is not None), default=None),
                measurable_safety_frames=sum(ok for ok, _, _ in ttc_observations),
                lane_changes=event_summary(identified_events))


def sample_distribution(values):
    measured = sorted(value for value in values if value is not None)
    return dict(n=len(measured), total=len(values), mean=mean(measured) if measured else None,
                minimum=min(measured, default=None), maximum=max(measured, default=None), observations=measured)


def aggregate_episodes(episodes, events):
    decided = [row for row in episodes if row["terminal_known"]]
    merge = [row["merge_completed"] for row in episodes if row["merge_completed"] is not None]
    task = {key: ratio(sum(row["terminal_reason"] == reason for row in decided), len(decided))
            for key, reason in (("d3_arrival", "Arrived"), ("missed_exit", "Missed Exit"),
                                ("timeout", "Timeout"), ("stalled", "Stalled"))}
    task.update(merge_success=ratio(sum(merge), len(merge)), episodes=len(episodes), terminal_episodes=len(decided),
                arrived_without_active_lane_change=sum(row["arrived_without_active_lane_change"] for row in episodes),
                arrived_after_return_to_lane_zero=sum(row["arrived_after_return_to_lane_zero"] for row in episodes))
    safety = dict(collision=ratio(sum(row["collision"] for row in decided), len(decided)),
                  emergency_stop=ratio(sum(row["emergency_stop"] for row in decided), len(decided)),
                  observed_collisions=sum(row["collision"] for row in episodes),
                  observed_emergency_stops=sum(row["emergency_stop"] for row in episodes),
                  min_same_lane_ttc_s=sample_distribution([row["min_same_lane_ttc_s"] for row in episodes]),
                  dangerous_events=sum(row["is_dangerous"] is True for row in events))
    efficiency = {}
    for name, group in (("arrived", [row for row in decided if row["terminal_reason"] == "Arrived"]),
                        ("failed", [row for row in decided if row["terminal_reason"] != "Arrived"]),
                        ("censored", [row for row in episodes if not row["terminal_known"]])):
        efficiency[name] = {key: sample_distribution([row[key] for row in group])
                            for key in ("travel_time_s", "active_time_s", "mean_speed_mps", "stopped_time_s",
                                        "time_loss_last_observed_s")}
    return dict(task=task, safety=safety, efficiency=efficiency, effective_lane_changes=event_summary(events))


def driving_folders(root):
    root = Path(root)
    return sorted({path.parent.resolve() for path in root.rglob("manifest.json")
                   if (path.parent / "events.jsonl.gz").is_file()})


def archived_pair(path):
    pair = load(path)
    traces = {side: load(path.parent / side / "branch.json.gz")["trace"] for side in ("lc", "keep")}
    folders = driving_folders(path.parent / "lc")
    if len(folders) != 1:
        raise ValueError(f"Expected exactly one LC driving episode in {path.parent}")
    return pair, traces, folders[0]


def pair_sources(root):
    for path in sorted(Path(root).rglob("pair.json")):
        yield archived_pair(path)


def classify_pairs(sources, config):
    results, decisions = [], []
    for pair, traces, folder in sources:
        recorded = {row["event_id"]: row for row in rows(folder, "events")}
        maneuvers = {row["maneuver_id"]: row for row in rows(folder, "maneuvers")}
        observed = pair["lc_outcome"]["observed_events"]
        if not observed:
            decisions.append(classify({"decision_time": pair["decision_time"]}, config, pair, traces))
        for row in observed:
            event = recorded[row["event_id"]]
            results.append(classify(event, config, pair, traces, maneuvers.get(event.get("maneuver_id"))))
    return results, decisions


def evaluate_archives(output, config=EvaluationConfig(), *, pair_roots=(), episode_roots=(), sweep=False):
    start = perf_counter()
    # Diagnostic branches under a standard episode are never additional factual episodes.
    folders = set()
    pair_paths = {p.resolve() for root in pair_roots for p in Path(root).rglob("pair.json")}
    for root in episode_roots:
        root = Path(root).resolve()
        for path in driving_folders(root):
            if any(p.name == "pairs" and p.parent.name == "first" and p.is_relative_to(root)
                   for p in path.parents):
                continue
            folders.add(path)
            paired = path.parent.parent / "first" / "pairs"
            pair_paths.update(p.resolve() for p in paired.glob("*/pair.json"))
    folders = sorted(folders)
    sources = []  # Keep the trajectories in memory only when repeatedly sweeping thresholds.
    pair_ids = set()
    by_pair, decisions = [], []
    for path in sorted(pair_paths):
        source = archived_pair(path)
        pair_id = source[0]["pair_id"]
        if pair_id in pair_ids:
            raise ValueError("Repeated pair ID")
        pair_ids.add(pair_id)
        found, unlinked = classify_pairs([source], config)
        by_pair.extend(found)
        decisions.extend(unlinked)
        if sweep:
            sources.append(source)
    by_id = {row["event_id"]: row for row in by_pair}
    if len(by_id) != len(by_pair):
        raise ValueError("An Event ID appears in several pairs")
    episode_events, episodes = [], []
    first_reports = []
    for folder in folders:
        maneuvers = {row["maneuver_id"]: row for row in rows(folder, "maneuvers")}
        events = [by_id.get(event["event_id"]) or classify(event, config, maneuver=maneuvers.get(event.get("maneuver_id")))
                  for event in rows(folder, "events")]
        events.extend(classify(event, config) for event in rows(folder, "unattributed"))
        report_path = folder.parent.parent / "first" / "report.json"
        if config == EvaluationConfig() and report_path.is_file():
            report = load(report_path)
            retained = report["events"]
            first_reports.append(report)
            def identity(row):
                return row["event_id"], row["start_time"], row["physical_status"]
            if (report.get("classification_version") != VERSION or
                    [identity(row) for row in retained] != [identity(row) for row in events]):
                raise ValueError(f"First report does not match the original episode in {folder}")
            events = [{**row, **by_id[row["event_id"]]} if row["event_id"] in by_id else row for row in retained]
        episodes.append(episode_summary(folder, events))
        episode_events.extend(events)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    for name, value in (("paired-events", by_pair), ("decision-only", decisions), ("episode-events", episode_events),
                        ("episodes", episodes)):
        write(output / f"{name}.json", value)
    summary = dict(version=VERSION, config=asdict(config), paired=dict(pairs=len(pair_ids),
                   decision_only=len(decisions), **event_summary(by_pair)),
                   episodes=aggregate_episodes(episodes, episode_events))
    if first_reports and len(first_reports) == len(folders):
        from src.j2_first_evaluation import summarize
        summary["episodes"]["effective_lane_changes"] = summarize(
            episode_events, [t for r in first_reports for t in r["transitions"]],
            [a for r in first_reports for a in r["attempts"]], sum(r["summary"]["requested"] for r in first_reports),
            sum(r["summary"]["submitted"] for r in first_reports))
    if sweep:
        sensitivity = []
        for horizon in HORIZONS:
            for gain in (2., 5., 10.):
                for ttc in (.75, 1.5, 2.):
                    tuning = EvaluationConfig(horizon=horizon, min_gain_m=gain, conflict_ttc_s=ttc,
                                              excess_conflict_ticks=config.excess_conflict_ticks,
                                              min_safety_coverage=config.min_safety_coverage)
                    events, unlinked = classify_pairs(sources, tuning)
                    case_rows = events + unlinked
                    sensitivity.append(dict(config=asdict(tuning), summary=event_summary(events),
                                            cases=[dict(pair_id=row["pair_id"], category=row["lane_change_type"],
                                                        efficiency_benefit=row["efficiency_benefit"],
                                                        decision_efficiency=(row["decision_evidence"] or {}).get("efficiency_benefit"),
                                                        candidate=(row["safety_evidence"] or {}).get("candidate"))
                                                   for row in case_rows]))
        write(output / "sensitivity.json", sensitivity)
    summary["elapsed_s"] = perf_counter() - start
    summary["output_bytes_before_summary"] = sum(path.stat().st_size for path in output.iterdir())
    write(output / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=Path, action="append", default=[])
    parser.add_argument("--episodes", type=Path, action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--horizon", type=int, default=30, choices=HORIZONS)
    parser.add_argument("--min-gain-m", type=float, default=5.)
    parser.add_argument("--conflict-ttc-s", type=float, default=1.5)
    parser.add_argument("--sweep", action="store_true")
    args = parser.parse_args()
    if not args.pairs and not args.episodes:
        parser.error("Provide archived pair or driving episode input")
    evaluate_archives(args.output, EvaluationConfig(args.horizon, args.min_gain_m, args.conflict_ttc_s),
                      pair_roots=args.pairs, episode_roots=args.episodes, sweep=args.sweep)


if __name__ == "__main__":
    main()
