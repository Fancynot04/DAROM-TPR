"""Audit approximate SUMO labels against causal observations from the public executor."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path

import numpy as np

from src.envs.control import LANE_CHANGE_EDGES
from src.envs.j2_learning import J2Collector
from src.envs.j2_observation import HISTORY_END, TRAFFIC_DIM
from src.experiment_tracking import sha256
from src.j2_bc_expert import PilotEnv, contract
from src.j2_first_legal import map_proposal
from src.j2_lane_effectiveness import write

# SUMO 1.18.0, one-second setAcceleration with a 0.1 s simulation step.
# Calibrated against open-loop executor replay, using adjacent native speeds.
STEP_S = .1
INVERSE_ACCEL_GAIN = 1.1
LEFT, RIGHT, UNKNOWN = 2, 4, 1 << 30


def interval_direction(block, candidates):
    """One decision interval and its endpoint. Future evidence is used only as a target."""
    ego = block[0]["ego"]
    same_road = len(block) == 6 and all(f["ego"] and f["ego"]["road"] == ego["road"] for f in block)
    if not same_road or ego["road"] not in LANE_CHANGE_EDGES:
        return None, "motion_or_connection"
    states = [f.get("native_lc_state", {}) for f in block]
    if len(candidates) == 1 and candidates[0]["status"] == "completed":
        event = candidates[0]
        direction = event["target"] - event["source"]
        bit = LEFT if direction == 1 else RIGHT
        if (abs(direction) == 1 and ego["lane"] == event["source"] and ego["settled"]
                and any(s.get(str(direction), [0])[0] & bit for s in states)):
            return direction, "new_event"
        return None, "unconfirmed_onset"
    if candidates or not all(f["ego"]["settled"] and f["ego"]["lane"] == ego["lane"] for f in block):
        return None, "motion_or_connection"
    sides = [str(direction) for direction, side in ((1, "left"), (-1, "right"))
             if block[0]["lanes"][side]["legal_lateral_neighbor"]]
    if sides and all(d in s and not s[d][0] & (LEFT | RIGHT | UNKNOWN) for s in states[:-1] for d in sides):
        return 0, "settled_keep"
    return None, "state_uncertain"


def labels(trace, events):
    by_time = {round(f["time"], 3): i for i, f in enumerate(trace)}
    onsets = {}
    for event in events:
        start = by_time[round(event["start_time"], 3)]
        onsets.setdefault(start - start % 5, []).append(event)
    result = []
    for i, (pre, post) in enumerate(zip(trace, trace[1:])):
        other = post["ego"]
        accel = (other["speed_mps"] - pre["ego"]["speed_mps"]) / STEP_S if other else None
        request = None if accel is None else INVERSE_ACCEL_GAIN * accel
        valid = (request is not None and abs(request) <= 5. + 1e-5
                 and abs(accel - other["acceleration_mps2"]) < 1e-4)
        direction, kind = (None, "off_cycle")
        if i % 5 == 0:
            direction, kind = interval_direction(trace[i:i+6], onsets.get(i, []))
        result.append(dict(step=i, actual=accel, request=request, lon_valid=valid, direction=direction, kind=kind))
    return result


def target_neighbors_match(vehicle, pre, direction):
    if direction not in (-1, 1):
        return True
    side = "left" if direction == 1 else "right"
    queries = ((vehicle.getLeftLeaders, vehicle.getLeftFollowers) if direction == 1 else
               (vehicle.getRightLeaders, vehicle.getRightFollowers))
    for location, query in zip(("front", "rear"), queries):
        native = pre["lanes"][side][location]
        live = {k: gap + vehicle.getMinGap(k if location == "rear" else "ego")
                for k, gap in query("ego") if k}
        if native is None or len(native) != len(live):
            return False
        if any(n["vehicle_id"] not in live or n["net_gap_m"] is None
               or abs(n["net_gap_m"] - live[n["vehicle_id"]]) > 3. for n in native):
            return False
    return True


def replay(native, config, binary, route_sha, output, *, tracking=False, record_observations=False):
    meta = json.loads((native / "summary.json").read_text())
    with gzip.open(native / "trajectory.jsonl.gz", "rt") as stream:
        trace = [json.loads(line) for line in stream]
    runtime = meta["runtime"]
    if (runtime["input_route_sha256"] != route_sha or runtime["config_sha256"] != sha256(config)
            or runtime["version"] != "SUMO 1.18.0" or runtime["step_s"] != STEP_S):
        raise ValueError("Incompatible native input or simulator version")
    targets = labels(trace, meta["events"])
    if not targets:
        raise ValueError("Empty native trajectory")
    output.mkdir(parents=True, exist_ok=False)
    env = PilotEnv(config, binary, output / "sumo", route_sha256=route_sha)
    collector = J2Collector(env)
    counts = Counter()
    errors = []
    history = np.zeros((20, 2), dtype=np.float32)
    try:
        collector.reset()
        with gzip.open(output / "alignment.jsonl.gz", "wt") as stream:
            for pre, target in zip(trace, targets):
                frame = env.decision_frame()
                vehicle = env.world.conn.vehicle
                ego = pre["ego"]
                if abs(pre["time"] - frame.observation.simulation_time) > 1e-5:
                    raise ValueError("Native and replay clocks differ")
                same_lane = vehicle.getLaneID("ego") == ego["lane_id"]
                dx = vehicle.getLanePosition("ego") - ego["lane_position_m"]
                dv = vehicle.getSpeed("ego") - ego["speed_mps"]
                front = vehicle.getLeader("ego", 100.)
                peers = pre["lanes"]["current"]["front"]
                same_leader = (front[0] if front and front[0] else None) == (peers[0]["vehicle_id"] if peers else None)
                matched = same_lane and abs(dx) <= 2 and abs(dv) <= 1 and same_leader
                direction = target["direction"]
                legal = (direction == 0 or direction == 1 and frame.bounds[1] == 5
                         or direction == -1 and frame.bounds[0] == -5)
                peers_match = target_neighbors_match(vehicle, pre, direction)
                command = target["request"] or 0.
                if tracking and target["request"] is not None:
                    # Explicit diagnostic correction, never a native expert label.
                    command -= INVERSE_ACCEL_GAIN * (dv + (.3 * dx if same_lane else 0.)) / STEP_S
                proposal = np.array([np.clip(command, -5, 5), 5 * (direction or 0)], dtype=np.float32)

                obs = frame.observation.actor.copy()
                age = frame.observation.observation_age
                expected = history.copy()
                expected[min(age, 20):] = 0.
                if not np.array_equal(obs[TRAFFIC_DIM:HISTORY_END].reshape(20, 2), expected):
                    raise ValueError("Replay history contains a noncausal or misaligned action")
                result = collector.step(frame, map_proposal(frame, proposal))
                lat_valid = bool(result.advanced and matched and legal and peers_match and frame.lateral_mask)
                lon_valid = bool(result.advanced and matched and target["lon_valid"])
                if result.advanced:
                    history[1:] = history[:-1].copy()
                    history[0] = result.action
                counts.update(frames=1, matched=int(matched), lon_valid=int(target["lon_valid"]),
                              matched_lc=int(lat_valid and direction in (-1, 1)),
                              matched_brake=int(lon_valid and target["actual"] <= -2))
                actual = (result.info.get("control_trace") or {}).get("actual_acceleration_mps2")
                if target["lon_valid"] and actual is not None:
                    errors.append(abs(target["actual"] - actual))
                row = dict(**target, matched=matched, lane_equal=same_lane, dx=dx, dv=dv,
                           same_leader=same_leader, target_neighbors_match=peers_match, replay_legal=legal,
                           lat_valid=lat_valid, aligned_lon_valid=lon_valid, lateral_mask=frame.lateral_mask,
                           advanced=result.advanced, observation_age=age, time=pre["time"],
                           applied=result.action.tolist(), observed_accel=actual)
                if record_observations:
                    row["obs_actor"] = obs.tolist()
                stream.write(json.dumps(row, allow_nan=False) + "\n")
                if result.done:
                    break
        write(output / "summary.json", dict(
            seed=meta["seed"], mode=meta["mode"], tracking=tracking, native_result=meta["terminal_reason"],
            replay_result=result.info["terminal_reason"] or "native_horizon_ended", frames_native=len(targets),
            counts=counts, critical=sum(t["actual"] is not None and t["actual"] <= -2 for t in targets),
            verified_native_events=sum(e["status"] == "completed" for e in meta["events"]),
            label_types=dict(Counter(t["kind"] for t in targets)), accel_mae=float(np.mean(errors)) if errors else None,
            native_modes=[runtime["speed_mode"], runtime["lane_mode"]], bc_contract=contract(),
            labels=dict(source="passive_SUMO_trajectory_inference", longitudinal="finite_difference_crosschecked",
                        lateral="previous_decision_physical_onset_and_model_bits", inverse_accel_gain=INVERSE_ACCEL_GAIN,
                        steps_with_native_lc_state=sum(bool(f.get("native_lc_state")) for f in trace[:-1])),
            sumo_version=runtime["version"], native_route_sha256=route_sha, native_config_sha256=runtime["config_sha256"],
            replay_modes=[env.j2_world.runtime["speed_mode"], env.j2_world.runtime["lane_change_mode"]]))
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("native", "config", "sumo-binary", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--route-sha256", required=True)
    parser.add_argument("--tracking", action="store_true")
    parser.add_argument("--record-observations", action="store_true")
    args = parser.parse_args()
    replay(args.native, args.config, args.sumo_binary, args.route_sha256, args.output,
           tracking=args.tracking, record_observations=args.record_observations)
