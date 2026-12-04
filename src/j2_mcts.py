"""Pure UCT for J2 with an isolated SUMO worker and full history replay."""

import argparse
from collections import Counter
from dataclasses import asdict, dataclass, field, replace
import json
from math import ceil, log, sqrt
from pathlib import Path
from random import Random
import re
from statistics import mean, median
import subprocess
from time import perf_counter
import traceback
from xml.etree import ElementTree as ET

from traci.exceptions import FatalTraCIError, TraCIException

from src.envs.control import LANE_CHANGE_EDGES
from src.envs.j2_driving_samples import EGO, _vehicle, sample
from src.envs.j2_learning import J2Collector
from src.experiment_tracking import sha256
from src.j2_counterfactual import (
    DT, capture_prestate, digest, normalize_ids, reference_acceleration, replay_prefix, terminal_outcome, write_json,
)
from src.j2_counterfactual_metrics import RouteStation
from src.j2_driving_behavior import topology_transitions
from src.j2_implicit_reward import J2ImplicitRewardEnv


CONDITION = "无观测延迟、同 SUMO 模型推演的理想化规划基线"
MACRO_STEPS = 5
ACCELS = (-4., -2., 0., 1., 2.)
LATERALS = (0., -5., 5.)
ACTION_ORDER = tuple((a, lateral) for a in ACCELS for lateral in LATERALS)
FALLBACK = (-4., 0.)
HARD_FIRST = frozenset(("Collision", "Emergency Braking", "Missed Exit"))
TERMINAL_FAILURES = (*sorted(HARD_FIRST), "Stalled", "Timeout")
DEV_SEEDS = (44001, 44003, 44004, 44005, 44006)
FORMAL_SEEDS = tuple(range(22001, 22051))
PROFILE_ROOTS = ("following", "moving", "exit")
SEARCH_TIMES = ("startup", "reload", "replay", "rollout", "tree", "validation")
SEARCH_COUNTS = ("startup_calls", "reload_calls", "replay_calls", "replay_steps",
                 "future_calls", "predicted_steps")


@dataclass(frozen=True)
class SearchConfig:
    iterations: int = 30
    horizon_macros: int = 12
    exploration: float = sqrt(2)
    reference_speed_mps: float = 27.
    prepare_distance_m: float = 480.
    gap_lookahead_m: float = 100.
    clearance_base_m: float = 4.
    clearance_headway_s: float = 1.4
    route_seconds_per_lane: float = 6.
    gap_penalty_scale: float = 1.
    max_cost_s: float = 250.
    arrival_return: float = 1.
    arrival_time_weight: float = .25
    horizon_return: float = .5
    failure_return: float = -1.

    def score(self, elapsed, reason, remaining=0., lanes=0, split=0., gap_ratio=1.):
        if reason in TERMINAL_FAILURES:
            return self.failure_return, {"elapsed_s": elapsed, "terminal": reason}
        if reason == "Arrived":
            value = self.arrival_return - self.arrival_time_weight * min(elapsed / self.max_cost_s, 1.)
            return value, {"elapsed_s": elapsed, "terminal": reason}
        if reason is not None:
            raise ValueError(f"Unknown planning outcome: {reason}")
        urgency = 1. - min(max(split / self.prepare_distance_m, 0.), 1.)
        preparing = self.route_seconds_per_lane * lanes * urgency * (
            1. + self.gap_penalty_scale * (1. - gap_ratio)
        )
        cost = elapsed + remaining / self.reference_speed_mps + preparing
        return self.horizon_return - min(max(cost / self.max_cost_s, 0.), 1.), dict(
            elapsed_s=elapsed, remaining_m=remaining, remaining_time_s=remaining / self.reference_speed_mps,
            needed_lane_changes=lanes, distance_to_split_m=split, gap_ratio=gap_ratio,
            urgency=urgency, preparing_s=preparing, cost_s=cost,
        )

    def manifest(self):
        return {**asdict(self), "formula": {
            "clearance_m": "clearance_base_m + clearance_headway_s * current_speed_mps",
            "gap_ratio": "clip(min_adjacent_bumper_gap_m / clearance_m, 0, 1); 1 for no relevant neighbor",
            "urgency": "1 - clip(distance_to_E77_end_m / prepare_distance_m, 0, 1)",
            "preparing_s": "route_seconds_per_lane * required_lane_changes * urgency * (1 + gap_penalty_scale * (1 - gap_ratio))",
            "cost_s": "elapsed_s + remaining_distance_to_D3_destination_m/reference_speed_mps + preparing_s",
            "cutoff": "horizon_return - clip(cost_s/max_cost_s, 0, 1)",
            "arrived": "arrival_return - arrival_time_weight * clip(elapsed_s/max_cost_s, 0, 1)",
            "failure": "failure_return",
            "uct": "mean_return + exploration * sqrt(log(parent_visits)/child_visits)",
        }}


@dataclass
class Node:
    visits: int = 0
    total_value: float = 0.
    children: dict = field(default_factory=dict)
    outcomes: Counter = field(default_factory=Counter)
    first_macro_failures: Counter = field(default_factory=Counter)
    later_failures: Counter = field(default_factory=Counter)
    first_failure: dict | None = None
    last_breakdown: dict | None = None

    @property
    def mean(self):
        return self.total_value / self.visits if self.visits else None

    def update(self, value, outcome):
        self.visits += 1
        self.total_value += value
        self.outcomes[outcome] += 1


def legal_actions(env):
    ctl = env.control_state(EGO)
    position = env._route_lane_position(EGO)
    directions = {0.}
    if ctl.lateral_decision_due and ctl.road in LANE_CHANGE_EDGES and ctl.physical_phase != "unknown" and position:
        neighbors = env.route_lane_plans[EGO].lateral_neighbors.get(position, ())
        index, lane = position
        directions.update(raw for raw, shift in ((-5., -1), (5., 1)) if (index, lane + shift) in neighbors)
    return tuple(action for action in ACTION_ORDER if action[1] in directions)


def advance_macro(collector, action, *, history=None, write_step=None, timing=None):
    """Execute the same five microsteps in the search and in the driving process."""
    env = collector.env
    executed = 0
    terminal = None
    if not env.control_state(EGO).lateral_decision_due:
        raise RuntimeError("A macro action must begin on a J2 lateral decision frame")
    for index in range(MACRO_STEPS):
        started = perf_counter() if timing is not None else None
        frame = env.decision_frame()
        raw = (action[0], action[1] if index == 0 else 0.)
        route_node = env._route_lane_position(EGO) if write_step else None
        result = collector.step(frame, raw)
        terminal = terminal_outcome(result, frame)
        if result.advanced:
            executed += 1
            if history is not None:
                history.append(raw)
        if timing is not None:
            timing["execution_seconds"] += perf_counter() - started
        if write_step is not None:
            started = perf_counter()
            info = result.info
            conn = env.world.conn
            after = sample(env, collisions=conn.simulation.getCollidingVehiclesIDList(),
                           arrivals=conn.simulation.getArrivedIDList(),
                           emergency_stops=conn.simulation.getEmergencyStoppingVehiclesIDList())
            miss_basis = None
            if terminal and terminal["reason"] == "Missed Exit":
                plan = env.route_lane_plans[EGO]
                node = env.route_lane_positions[EGO] if result.advanced else route_node
                miss_basis = ("route_or_lane_unreachable" if node not in plan.signed_changes else
                              "approaching_nonconnecting_lane")
            write_step(dict(step=frame.observation.active_step, time_s=frame.observation.simulation_time,
                            requested=raw, advanced=result.advanced, control=info["control_trace"],
                            speed_before_mps=float(frame.observation.critic[2]),
                            intent=info["lateral_control_intent"], events=info["lateral_control_events"],
                            route_node_before=route_node, trajectory=after,
                            termination=terminal, missed_exit_basis=miss_basis))
            if timing is not None:
                timing["step_log_seconds"] += perf_counter() - started
        if terminal is not None:
            break
    return executed, terminal


class RouteCost:
    def __init__(self, env):
        plan = env.route_lane_plans[EGO]
        goal = env.route_goals[EGO]
        self.station = RouteStation(env.lane_network, plan)
        finish = len(plan.route) - 1
        split = finish - 1
        goal_offset, _ = self.station.lanes[finish, f"{goal.edge}_0"]
        start, length = self.station.lanes[split, f"{plan.route[split]}_0"]
        self.goal = goal_offset + goal.position
        self.split = start + length

    def evaluate(self, env, elapsed, terminal, config):
        if terminal:
            return config.score(elapsed, terminal["reason"])
        conn = env.world.conn
        vehicle = conn.vehicle
        ego = _vehicle(vehicle, EGO)
        station = self.station.position(ego)
        if station is None:
            raise RuntimeError(f"No common route station for {ego['lane_id']}")
        node = env._route_lane_position(EGO)
        signed = env.route_lane_plans[EGO].signed_changes.get(node)
        if signed is None:
            raise RuntimeError(f"Unreachable lane without task termination: {node}")
        gap_ratio = 1.
        if signed and ego["road"] in LANE_CHANGE_EDGES:
            side = "Left" if signed > 0 else "Right"
            desired = config.clearance_base_m + config.clearance_headway_s * ego["speed_mps"]
            gaps = []
            for role in ("Leaders", "Followers"):
                for other, gap in getattr(vehicle, f"get{side}{role}")(EGO):
                    if other and gap <= config.gap_lookahead_m:
                        gaps.append(gap + vehicle.getMinGap(EGO if role == "Leaders" else other))
            if gaps:
                gap_ratio = min(max(min(gaps) / desired, 0.), 1.)
        return config.score(elapsed, None, max(0., self.goal - station), abs(signed),
                            max(0., self.split - station), gap_ratio)


def select_action(node, legal, config):
    unvisited = [action for action in legal if action not in node.children]
    if unvisited:
        return unvisited[0], True
    def ucb(action):
        child = node.children[action]
        return child.mean + config.exploration * sqrt(log(node.visits) / child.visits)
    return max(legal, key=ucb), False


def select_root(root):
    eligible = [(action, child) for action, child in root.children.items()
                if not HARD_FIRST.intersection(child.first_macro_failures)]
    if eligible:
        action, _ = max(eligible, key=lambda entry: (entry[1].visits, entry[1].mean, -ACTION_ORDER.index(entry[0])))
        return action, None
    return FALLBACK, "all_visited_rejected" if root.children else "budget_no_visited_action"


def root_state(env):
    state = capture_prestate(env, env.decision_frame(), sample(env))
    conn = env.world.conn
    detector = env.stall_detectors[EGO]
    state["stall_window"] = dict(clear=list(detector.clear_progress), pending=detector.pending_progress,
                                 previous=detector.previous_raw, block_started=detector.block_started,
                                 first_clear=detector.first_clear_time, block_cleared=detector.block_cleared_window,
                                 trigger=detector.trigger_time, block_reason=detector.block_reason)
    vehicle = conn.vehicle
    state["active_modes"] = (vehicle.getSpeedMode(EGO), vehicle.getLaneChangeMode(EGO), vehicle.getMaxSpeedLat(EGO))
    return digest(state)


def summary_rows(root, legal):
    rows = []
    for action in legal:
        child = root.children.get(action, Node())
        rows.append(dict(action=action, visits=child.visits, q=child.mean, outcomes=dict(child.outcomes),
                         rejected=bool(HARD_FIRST.intersection(child.first_macro_failures)),
                         first_macro_failures=dict(child.first_macro_failures), first_failure=child.first_failure,
                         later_failures=dict(child.later_failures),
                         score_example=child.last_breakdown))
    return rows


def search(live, worker, history, config, rng, *, deadline=None):
    """A new tree per real decision. Only the caller applies the selected action."""
    started = perf_counter()
    root = Node()
    root_legal = legal_actions(live)
    preterminal = live.has_pre_action_missed_exit()
    expected = None if preterminal else root_state(live)
    if live.active_steps[EGO] != len(history):
        raise RuntimeError("The real action history is incomplete")
    times = Counter()
    counts = Counter()
    samples = []
    expired = False
    error = None
    times["validation"] = perf_counter() - started
    try:
        for _ in range(0 if preterminal else config.iterations):
            if deadline is not None and perf_counter() >= deadline:
                expired = True
                break
            # A pending training transition belongs only to its discarded rollout.
            worker = J2Collector(worker.env)
            env = worker.env
            world = env.j2_world
            reset_kind = "reload" if world.reload_on_reset and world.conn is not None else "startup"
            counts[f"{reset_kind}_calls"] += 1
            start = perf_counter()
            try:
                worker.reset()
            finally:
                times[reset_kind] += perf_counter() - start
            start = perf_counter()
            counts["replay_calls"] += 1
            try:
                _, preceding = replay_prefix(worker, history, fingerprint=False, reset=False)
            finally:
                times["replay"] += perf_counter() - start
                counts["replay_steps"] += env.active_steps[EGO]
            start = perf_counter()
            if preceding or env.world.conn is live.world.conn or root_state(env) != expected:
                raise RuntimeError("Independent replay did not restore the real decision state")
            evaluator = RouteCost(env)
            times["validation"] += perf_counter() - start
            node = root
            tree_path = []
            terminal = None
            first_terminal = None
            all_steps = 0
            counts["future_calls"] += 1
            for depth in range(config.horizon_macros):
                advance_started = perf_counter()
                legal = legal_actions(env)
                times["rollout"] += perf_counter() - advance_started
                start = perf_counter()
                action, expanded = select_action(node, legal, config)
                child = node.children.get(action, Node()) if expanded else node.children[action]
                tree_path.append((node, action, child))
                times["tree"] += perf_counter() - start
                start = perf_counter()
                steps, terminal = advance_macro(worker, action)
                if depth == 0:
                    first_terminal = terminal
                all_steps += steps
                counts["predicted_steps"] += steps
                times["rollout"] += perf_counter() - start
                node = child
                if terminal or expanded:
                    break
            counts["depth"] = max(counts["depth"], len(tree_path))
            tree_steps = all_steps
            random_macros = 0
            start = perf_counter()
            for _ in range(len(tree_path), config.horizon_macros):
                if terminal:
                    break
                action = rng.choice(legal_actions(env))
                steps, terminal = advance_macro(worker, action)
                all_steps += steps
                counts["predicted_steps"] += steps
                random_macros += 1
            value, breakdown = evaluator.evaluate(env, all_steps * DT, terminal, config)
            times["rollout"] += perf_counter() - start
            outcome = terminal["reason"] if terminal else "Horizon"
            start = perf_counter()
            root.update(value, outcome)
            for parent, action, child in tree_path:
                parent.children[action] = child
                child.update(value, outcome)
            first = tree_path[0][2]
            samples.append(dict(root_action=tree_path[0][1], tree_depth=len(tree_path), tree_steps=tree_steps,
                                random_macros=random_macros, random_steps=all_steps - tree_steps,
                                predicted_steps=all_steps, outcome=outcome, value=value,
                                first_macro_terminal=first_terminal, terminal=terminal))
            first.last_breakdown = dict(value=value, **breakdown)
            if first_terminal and first_terminal["reason"] in TERMINAL_FAILURES:
                first.first_macro_failures[first_terminal["reason"]] += 1
                first.first_failure = first_terminal
            elif outcome in TERMINAL_FAILURES:
                first.later_failures[outcome] += 1
            times["tree"] += perf_counter() - start
    except (TraCIException, FatalTraCIError, OSError, RuntimeError) as exc:
        error = f"{type(exc).__name__}: {exc}"
        worker.env.close()
    start = perf_counter()
    if expected is not None and root_state(live) != expected:
        raise RuntimeError("The driving state changed during isolated search")
    times["validation"] += perf_counter() - start
    start = perf_counter()
    expired |= deadline is not None and perf_counter() >= deadline
    if expired:
        action, fallback = None, None
    elif preterminal:
        action, fallback = FALLBACK, "terminal_before_decision"
    else:
        action, fallback = (FALLBACK, "prediction_error") if error else select_root(root)
    actions = summary_rows(root, root_legal)
    unvisited = [a for a in root_legal if a not in root.children]
    times["tree"] += perf_counter() - start
    return action, dict(iterations=root.visits, requested_iterations=config.iterations, fallback=fallback, error=error,
                        computation_limit=expired, depth=counts["depth"], legal_count=len(root_legal),
                        unvisited=unvisited, first_expansion_order=list(root.children), simulations=samples,
                        **{key: counts[key] for key in SEARCH_COUNTS},
                        **{f"{key}_seconds": times[key] for key in SEARCH_TIMES},
                        seconds=perf_counter() - started, actions=actions)


def make_worker(config, route_hash, binary, folder, *, reload=False):
    env = J2ImplicitRewardEnv(config, binary, folder, route_sha256=route_hash)
    env.j2_world.reload_on_reset = reload
    # Hashed inputs keep the same XML parsing options when TraCI reloads SUMO.
    env.j2_world.skip_schema_validation = True
    return J2Collector(env)


def jsonl(stream, row):
    started = perf_counter()
    stream.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
    stream.flush()
    return perf_counter() - started


def run_episode(config, route_hash, binary, folder, settings, search_seed, cutoff, backend, wall_limit=None):
    start = perf_counter()
    deadline = None if wall_limit is None else start + wall_limit
    live = make_worker(config, route_hash, binary, folder / "live")
    env = live.env
    worker = make_worker(config, route_hash, binary, folder / "search", reload=backend == "reload")
    runtime = env.j2_world.runtime
    history = []
    decisions = []
    term = None
    error = None
    computation_cutoff = False
    rng = Random(search_seed)
    try:
        start_reset = perf_counter()
        live.reset()
        runtime["reset_seconds"] = perf_counter() - start_reset
        vehicle = env.world.conn.vehicle
        sim = env.world.conn.simulation
        runtime.update(insertion_time=sim.getTime(), insertion_lane=vehicle.getLaneID(EGO),
                       insertion_speed=vehicle.getSpeed(EGO), termination_version=env.termination_version,
                       max_active_steps=env.max_active_steps, stalled_block_grace_s=env.stalled_block_grace_s,
                       background_default_car_follow=sim.getOption("default.carfollowmodel"),
                       background_lane_change_model="SL2015 (0.8 m sublanes; archived vTypes use default)")
        namespace = env.controllers[EGO].execution._episode_id
        initial = sample(env)
        with ((folder / "steps.jsonl").open("x") as steps,
              (folder / "decisions.jsonl").open("x") as log_stream,
              (folder / "log-timing.jsonl").open("x") as log_timing):
            while term is None and (cutoff is None or len(decisions) < cutoff):
                if deadline is not None and perf_counter() >= deadline:
                    computation_cutoff = True
                    break
                action, row = search(env, worker, history, settings, rng, deadline=deadline)
                decision = dict(step=env.active_steps[EGO], time_s=sim.getTime(),
                                route_node=env._route_lane_position(EGO), selected=action, **row)
                timing = Counter(execution_seconds=0., step_log_seconds=0.)
                if action is not None:
                    _, term = advance_macro(live, action, history=history, timing=timing,
                                            write_step=lambda data: jsonl(steps, normalize_ids(data, namespace)))
                decision.update(timing, terminal=term, applied=action is not None)
                log_seconds = jsonl(log_stream, decision)
                jsonl(log_timing, dict(step=decision["step"], decision_log_seconds=log_seconds))
                decision["decision_log_seconds"] = log_seconds
                decisions.append(decision)
                if action is None:
                    computation_cutoff = True
                    break
        record = episode_metrics(folder / "steps.jsonl", initial)
    except (TraCIException, FatalTraCIError, RuntimeError, OSError, ValueError) as exc:
        error = f"{type(exc).__name__}: {exc}"
        (folder / "error.log").write_text(traceback.format_exc())
        record = {}
    finally:
        try:
            worker.env.close()
        finally:
            env.close()
    prediction_times = sorted(r["seconds"] for r in decisions)
    timings = dict(median_s=median(prediction_times), p95_s=prediction_times[ceil(len(prediction_times) * .95) - 1],
                   max_s=prediction_times[-1]) if prediction_times else {}
    timings.update({key: sum(row[key] for row in decisions) for key in (
        *(f"{kind}_seconds" for kind in SEARCH_TIMES), "execution_seconds",
        "step_log_seconds", "decision_log_seconds")})
    result = dict(condition=CONDITION, runtime=runtime, search_seed=search_seed, search=settings.manifest(),
                  cutoff=cutoff, terminal=term, disposition=("Runtime Error" if error else term["reason"] if term
                                                            else "Computation Cutoff" if computation_cutoff
                                                            else "Diagnostic Cutoff"), error=error, wall_limit_s=wall_limit,
                  wall_seconds=perf_counter() - start, active_steps=len(history), duration_s=len(history) * DT,
                  travel_time_s=len(history) * DT if term and term["reason"] == "Arrived" else None,
                  decisions=len(decisions), restore=backend, decision_times=timings,
                  fallback_counts=dict(Counter(r["fallback"] for r in decisions if r["fallback"])),
                  applied_decisions=sum(r["applied"] for r in decisions),
                  all_root_actions_visited=sum(not r["unvisited"] for r in decisions),
                  **{key: sum(r[key] for r in decisions) for key in SEARCH_COUNTS}, action_metrics=record)
    write_json(folder / "summary.json", result)
    return result


def episode_metrics(path, initial):
    with path.open() as stream:
        records = [json.loads(row) for row in stream]
    acted = [row for row in records if row["advanced"]]
    trace = [initial] + [row["trajectory"] for row in acted]
    intents = [row["intent"] for row in acted if row["intent"]["lateral_decision_due"]]
    execution = Counter(event["event"] for row in records for event in row["events"])
    ttc = [pair["ttc_s"] for frame in trace for pair in frame["lanes"].get("current", {}).get("front") or ()
           if pair["ttc_s"] is not None]
    connections = topology_transitions(trace)
    speeds = [row["speed_before_mps"] for row in acted]
    return dict(requested=sum(bool(intent["actor_direction"]) for intent in intents),
                submitted=execution["submitted"], overwritten=execution["overwritten"],
                deduplicated=sum(row["disposition"].startswith("duplicate_") for row in intents),
                physical_completed=execution["completed"], connections=connections,
                effective=None, effectiveness_status="LC/KEEP counterfactual not recorded",
                mean_speed_mps=mean(speeds) if speeds else None,
                min_current_front_ttc_s=min(ttc, default=None), measurable_current_front_ttc_frames=len(ttc))


def profile(config, route_hash, binary, folder, settings, search_seed, backend, iterations_by_root):
    """Measure independent roots reached by a scripted prefix on a development seed."""
    live = make_worker(config, route_hash, binary, folder / "reference")
    worker = make_worker(config, route_hash, binary, folder / "search", reload=backend == "reload")
    rng = Random(search_seed)
    history = []
    seen = {}
    terminal = None
    started = perf_counter()
    try:
        live.reset()
        env = live.env
        while terminal is None and len(history) < 1500 and "exit" not in seen:
            row = sample(env)
            ego = row["ego"]
            state = env.control_state(EGO)
            front = row["lanes"]["current"]["front"] or ()
            name = None
            if "following" not in seen and any(0 < (item["net_gap_m"] or 0) <= 60 for item in front):
                name = "following"
            if "moving" not in seen and state.physical_phase == "moving":
                name = "moving"
            if "exit" not in seen and ego["road"] == "E77" and ego["lane_remaining_m"] <= 120.:
                name = "exit"
            if name:
                budget = replace(settings, iterations=iterations_by_root[name])
                action, measurement = search(env, worker, history, budget, rng)
                seen[name] = dict(step=len(history), selected=action, ego=ego, lanes=row["lanes"],
                                  control=asdict(state), **measurement)
                log_started = perf_counter()
                write_json(folder / f"{name}.json", dict(measurement=seen[name], prefix=history))
                seen[name]["profile_log_seconds"] = perf_counter() - log_started
                print(name, len(history), measurement["iterations"], round(measurement["seconds"], 3), flush=True)
                if name == "exit":
                    break
            lateral = 0.
            if ("moving" not in seen and ego["road"] == "E76" and ego["lane"] == 0
                    and 300. < ego["lane_remaining_m"] < 630.
                    and state.physical_phase == "idle" and state.request_phase in ("none", "expired")
                    and (0., 5.) in legal_actions(env)):
                lateral = 5.
            _, terminal = advance_macro(live, (reference_acceleration(env), lateral), history=history)
    finally:
        try:
            worker.env.close()
        finally:
            live.env.close()
    result = dict(disposition="Diagnostic Cutoff", restore=backend, cases=seen, terminal=terminal,
                  unreached=sorted(set(PROFILE_ROOTS) - seen.keys()), active_steps=len(history),
                  runtime=live.env.j2_world.runtime, wall_seconds=perf_counter() - started)
    write_json(folder / "summary.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("traffic", "sumo-binary", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--seed", type=int, action="append")
    target.add_argument("--formal-all", action="store_true")
    parser.add_argument("--iterations", type=int, default=30, help="Rollouts per root (default: 30).")
    parser.add_argument("--max-decisions", type=int, help="Stop after a short diagnostic, for development seeds only.")
    parser.add_argument("--search-seed", type=int, default=42)
    parser.add_argument("--traffic-index", type=Path, help="Archived manifest, default: TRAFFIC/input-index.json.")
    parser.add_argument("--source-commit", help="Full Git SHA for an archived source tree without Git metadata.")
    parser.add_argument("--replay-backend", choices=("fresh", "reload"), default="fresh",
                        help="Reset replay, either with a fresh search process or a full in-process TraCI reload.")
    parser.add_argument("--profile", action="store_true",
                        help="Measure three reference states on a development seed; no driving outcome evaluation.")
    parser.add_argument("--profile-iterations", type=int, nargs=3, metavar=("FOLLOWING", "MOVING", "EXIT"))
    parser.add_argument("--max-wall-seconds", type=float, help="Stop driving when the per-episode wall budget is spent.")
    args = parser.parse_args()
    index_file = args.traffic_index or args.traffic / "input-index.json"
    index = json.loads(index_file.read_text())
    if index["tier"] != "Medium":
        parser.error("Use an archived J2 Medium input manifest")
    seeds = tuple(args.seed) if args.seed else FORMAL_SEEDS
    formal = any(seed in FORMAL_SEEDS for seed in seeds)
    if formal and (index["eval_seeds"] != list(FORMAL_SEEDS) or any(s not in FORMAL_SEEDS for s in seeds)
                   or args.max_decisions is not None or args.profile):
        parser.error("Formal seeds require the frozen holdout manifest and the natural task time limit")
    if not formal and not set(seeds) <= set(DEV_SEEDS):
        parser.error(f"Development seeds must come from the preregistered set {DEV_SEEDS}")
    if len(set(seeds)) != len(seeds) or args.iterations < 1 or (args.max_decisions is not None and args.max_decisions < 1):
        parser.error("Use distinct seeds and a positive budget")
    if args.profile and args.max_decisions is not None:
        parser.error("Profiling is separate from the closed-loop diagnostic")
    if args.max_wall_seconds is not None and (args.profile or not 0 < args.max_wall_seconds < float("inf")):
        parser.error("The per-episode wall budget must be positive and finite and applies only to driving")
    if args.profile_iterations is not None and (not args.profile or min(args.profile_iterations) < 1):
        parser.error("Provide three positive budgets for profiling only")
    profile_iterations = dict(zip(PROFILE_ROOTS, args.profile_iterations or [args.iterations] * len(PROFILE_ROOTS)))
    inputs = []
    missing = []
    for seed in seeds:
        entry = index["files"].get(str(seed))
        config = args.traffic / "inputs" / "medium" / str(seed) / "episode.sumocfg"
        if not entry or not config.is_file():
            missing.append(f"{seed}: absent manifest entry or {config}")
            continue
        root = ET.parse(config).getroot()
        route = config.parent / root.find("input/route-files").attrib["value"]
        if not route.is_file():
            missing.append(f"{seed}: absent route {route}")
            continue
        if sha256(config) != entry["config_sha256"]:
            raise ValueError(f"Configuration SHA-256 mismatch for {seed}")
        if sha256(route) != entry["route_sha256"] or int(root.find("random_number/seed").attrib["value"]) != seed:
            raise ValueError(f"Route SHA-256 or SUMO seed mismatch for {seed}")
        inputs.append((seed, config, entry["route_sha256"]))
    if missing:
        parser.error("\n".join(missing))
    source_root = Path(__file__).resolve().parents[1]
    git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=source_root, capture_output=True, text=True)
    source_commit = git.stdout.strip() if git.returncode == 0 else args.source_commit
    if args.source_commit and (not re.fullmatch("[a-f0-9]{40}", args.source_commit) or
                               source_commit != args.source_commit):
        parser.error("The full archived Git commit must match the checkout when present")
    settings = SearchConfig(iterations=args.iterations)
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "manifest.json",
               dict(condition=CONDITION, seeds=seeds, input_index_sha256=sha256(index_file),
                    source_commit=source_commit,
                    source_sha256={str(path.relative_to(source_root)): sha256(path)
                                   for path in sorted((source_root / "src").rglob("*.py"))},
                    restore=args.replay_backend, search_seed=args.search_seed, search=settings.manifest(),
                    max_wall_seconds=args.max_wall_seconds, profile_iterations=profile_iterations if args.profile else None,
                    action_order=ACTION_ORDER, fallback=FALLBACK, macro_steps=MACRO_STEPS, micro_step_s=DT))
    results = []
    for seed, config, route_hash in inputs:
        folder = args.output / str(seed)
        folder.mkdir()
        if args.profile:
            row = profile(config, route_hash, args.sumo_binary, folder, settings, args.search_seed,
                          args.replay_backend, profile_iterations)
        else:
            row = run_episode(config, route_hash, args.sumo_binary, folder, settings, args.search_seed,
                              args.max_decisions, args.replay_backend, args.max_wall_seconds)
        results.append(dict(seed=seed, summary=str(folder / "summary.json"), outcome=row["disposition"]))
        print(seed, row["disposition"], row["active_steps"], flush=True)
    write_json(args.output / "status.json", results)
    return any(r["outcome"] == "Runtime Error" for r in results)


if __name__ == "__main__":
    raise SystemExit(main())
