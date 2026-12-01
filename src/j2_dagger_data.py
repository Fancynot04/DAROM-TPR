"""Align an independently driven student trajectory with prospective V2 supervision."""
from collections import Counter
import gzip
import json
from pathlib import Path

import numpy as np

from src.envs.control import parse_action
from src.envs.j2_observation import ACTOR_DIM, HISTORY_END, TRAFFIC_DIM
from src.j2_bc import read_episode
from src.j2_bc_expert import EXPERT_V2, contract

STRATA = ("ordinary", "brake", "recovery", "wait", "prepare", "postmerge")
FIELDS = ("obs", "acc", "bounds", "cls", "lon", "lat", "coupled", "stratum", "prepare",
          "low", "postmerge", "opportunity", "missed", "hazard", "seed", "step", "block")


def stream(path):
    with gzip.open(path, "rt") as f:
        yield from map(json.loads, f)


def reserved(seed):
    return 22001 <= seed <= 22050 or 49001 <= seed <= 49020


def context(frame, direction):
    ego, control = frame["ego"], frame["control"]
    active = control["physical_request"] or (control["request"] if control["request_phase"] == "live" else None)
    wanted = 1 if ego["road"] == "E75" and ego["lane"] == 0 else int(np.sign(ego["min_lane_changes_signed"] or 0))
    offset = direction or wanted
    if active and active["request_road"] == ego["road"]:
        offset = active["direction"] if ego["lane"] == active["source_lane"] else -active["direction"]
    side = {1:"left", -1:"right", 0:"current"}[offset]
    return side, active, frame["lanes"]["current"], frame["lanes"][side]


def confidence(frame, acceleration, direction, lat_valid, bad_tail):
    """Screen quality of a simulated expert query. Coupled acceleration stays in the joint batch."""
    ego, control = frame["ego"], frame["control"]
    side, active, lane, target = context(frame, direction)
    coupled = direction != 0 and acceleration > 0
    if bad_tail or ego["min_lane_changes_signed"] is None or control["uncertainty_reason"] or frame["sample_status"] != "available":
        return False, False, coupled, "terminal_or_uncertain"
    def measured(x):
        return all(x[k] is not None and all(v["ttc_status"] != "unavailable" for v in x[k]) for k in ("front","rear"))
    if not measured(lane):
        return False, False, coupled, "unknown_current_gap"
    if direction and (not lat_valid or not target["legal_lateral_neighbor"] or not measured(target)):
        return False, False, coupled, "unknown_target"
    if acceleration > 0:
        if any(v["ttc_s"] is not None and v["ttc_s"] < 3. for v in lane["front"]):
            return False, lat_valid, coupled, "closing_leader"
        if (direction or active) and (not measured(target) or any(
                v["ttc_s"] is not None and v["ttc_s"] < 3 for k in ("front","rear") for v in target[k])):
            return False, False, coupled, "target_conflict"
        if ego["road"] == "E75" and ego["lane"] == 0 and not direction and not active:
            # Without an accompanying request, require room to remain on the ramp and stop:
            # one second tracking the label, then a 3 m/s² stop and a 3 m margin.
            speed = ego["speed_mps"]
            needed = speed + .5*acceleration + (speed+acceleration)**2/6. + 3.
            if ego["lane_remaining_m"] < needed:
                return False, lat_valid, False, "requires_unissued_lane_change"
    return True, lat_valid, coupled, "joint_request" if coupled else "observed_state"


def pack_episode(path, role, source, *, expected_seed, expected_route, checkpoint_sha=None, output=None):
    path = Path(path)
    if role not in ("train","val") or reserved(expected_seed):
        raise ValueError("Reserved seed or invalid data role")
    if source == "expert":
        meta, rows = read_episode(path, role, "v2")
        if meta["terminal_reason"] != "Arrived":
            raise ValueError("Expected successful original demonstration")
    elif source == "student":
        meta = json.loads((path/"summary.json").read_text())
        if (not checkpoint_sha or meta["checkpoint_sha256"] != checkpoint_sha or meta["split"] != "eval"
                or meta["controller"] != "A" or "expert_component" in meta):
            raise ValueError("Unverified student driver")
        rows = stream(path/"diagnostic.jsonl.gz")
    else:
        raise ValueError("Invalid source")
    rt = meta["runtime"]
    if (meta["seed"] != expected_seed or rt["input_route_sha256"] != expected_route or meta["bc_contract"] != contract()
            or (rt["speed_mode"],rt["lane_change_mode"],rt["step_s"]) != (32,0,.1)):
        raise ValueError("Episode contract mismatch")
    trajectory, = (path/"driving").glob("episode-*/trajectory.jsonl.gz")
    history = np.zeros((20,2),np.float32)
    tensors = {k:[] for k in FIELDS}
    reasons = Counter()
    previous, block = None, 0
    log = gzip.open(output,"xt") if output else None
    try:
        frames = stream(trajectory)
        for i, row in enumerate(rows):
            frame = next(frames)
            ego = frame["ego"]
            obs = np.asarray(row["obs_actor"],np.float32)
            age = int(obs[HISTORY_END])
            visible = history.copy()
            visible[min(age,20):] = 0.
            if (row["step"] != i or frame["active_step"] != i or abs(frame["time"]-row["time"]) > 1e-6
                    or obs.shape != (ACTOR_DIM,) or not np.isfinite(obs).all() or age < 0
                    or not np.array_equal(obs[TRAFFIC_DIM:HISTORY_END].reshape(20,2),visible)
                    or abs(obs[2]-ego["speed_mps"]) > 1e-4):
                raise ValueError(f"Misaligned pre-action state {path} step {i}")
            student = source == "student"
            teacher = row["shadow"] if student else row
            request = teacher["mapped"] if student else row["mapped_request"]
            direction = parse_action(request)[1]
            accel = float(request[0])
            lat = bool(teacher["lat_valid"])
            applied = row["intent"]["raw_action"] if student else row["feedback"]["intent"]["raw_action"]
            if student:
                if (teacher["expert"] != EXPERT_V2 or row["observation_age"] != age or
                        row["lateral_mask"] != (i%5==0) or row["lane"] != ego["lane"] or row["road"] != ego["road"]
                        or not np.allclose(applied,[row["actor_raw"][0],row["mapping"]["after"]])
                        or not np.isclose(np.clip(teacher["raw"][0],-5,5),accel)):
                    raise ValueError(f"Misaligned query {path} step {i}")
                bad_tail = meta["terminal_reason"] in ("Collision","Emergency Braking") and i >= meta["episode_steps"]-10
                lon, lat, coupled, why = confidence(frame,accel,direction,lat,bad_tail)
                if row["lateral_mask"] and teacher["raw"][1] != direction:
                    lon, lat, why = False, False, "infeasible_teacher_direction"
            else:
                lon, coupled, why = row["lon_valid"], direction!=0 and accel>0, "original_demonstration"
            if lat and i%5:
                raise ValueError("Off-cycle lateral supervision")
            prepare = ego["road"] == "E75" and ego["lane"] == 0
            low = ego["speed_mps"] < 1.
            post = bool(ego["merge_completed"] and ego["road"] in ("E75","E76"))
            fronts = frame["lanes"]["current"]["front"] or []
            hazard = any(x["ttc_s"] is not None and x["ttc_s"] < 3. for x in fronts)
            tag = ("brake" if accel <= -2. else "recovery" if low and accel >= 1. else
                   "wait" if low and accel <= 0. else "prepare" if prepare else "postmerge" if post else "ordinary")
            key = (tag,lon,coupled)
            if key != previous:
                block += 1
                previous = key
            opportunity = bool(prepare and lat and direction==1)
            fields = (obs,accel/5.,row["bounds"],direction+1,lon,lat,coupled,STRATA.index(tag),prepare,low,
                      post,opportunity,opportunity and parse_action(applied)[1]==0,hazard,expected_seed,i,block)
            for k,val in zip(FIELDS,fields,strict=True):
                tensors[k].append(val)
            reasons[why] += 1
            if log:
                side, active, current, target = context(frame, direction)
                log.write(json.dumps(dict(step=i,seed=expected_seed,time=row["time"],terminal=meta["terminal_reason"],
                    obs_actor=row["obs_actor"],executed_history=history.tolist(),observation_age=age,
                    control=frame["control"],student_raw=row["actor_raw"],
                    student_applied=applied,expert=teacher,bounds=row["bounds"],due=row["lateral_mask"],
                    current=current,target=target,target_side=side,feedback=row["actual"],execution_intent=row["intent"],
                    lon_valid=lon,lat_valid=lat,coupled=coupled,confidence_reason=why,state=tag),allow_nan=False)+'\n')
            history[1:] = history[:-1].copy()
            history[0] = applied
    finally:
        if log:
            log.close()
    if len(tensors["step"])!=meta["episode_steps"]:
        raise ValueError("Incomplete query episode")
    arrays={k:np.asarray(v) for k,v in tensors.items()}
    return arrays,dict(seed=expected_seed,route=expected_route,source=source,split=role,terminal=meta["terminal_reason"],
                       frames=len(arrays["step"]),confidence=dict(reasons))
