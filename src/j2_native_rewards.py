"""Native-inspired scoring used by C-Hybrid-Native and offline rescoring."""

from dataclasses import dataclass, replace
from math import sqrt

from src.envs.j2_native_observation import ROLES, SIDES, Status
from src.envs.route_lane_plan import UNREACHABLE_LANE_CHANGES


LEGACY_VERSION = "j2_c_hybrid_native_v1"
VERSION = "j2_c_hybrid_native_v2"


@dataclass(frozen=True)
class NativeRewardSettings:
    tau_s: float = 1.
    minimum_gap_m: float = 2.5
    ego_decel_mps2: float = 5.
    traffic_decel_mps2: float = 4.5
    speed_deficit_scale_mps: float = 5.
    front_weight: float = .2
    rear_weight: float = .2
    speed_weight: float = .01
    speed_scale_mps: float = 30.
    gain_weight: float = .01
    gain_scale_mps: float = 10.
    speed_horizon_s: float = 5.
    safety_horizon_s: float = 4.
    forecast_accel_mps2: float = 1.5
    route_weight: float = .02
    route_speed_mps: float = 25.
    seconds_per_change: float = 4.
    route_buffer_s: float = 4.
    route_start_offset_m: float = 0.
    efficiency_start_m: float | None = 300.
    legacy_maneuver_weight: float = 1.


SETTINGS = NativeRewardSettings()
SETTINGS_BY_VERSION = {LEGACY_VERSION: replace(SETTINGS, efficiency_start_m=None), VERSION: SETTINGS}


def clip_unit(value):
    return min(1., max(0., value))


def braking_margin(gap, follower_speed, leader_speed, follower_decel, leader_decel, settings=SETTINGS):
    leader_stop = leader_speed**2 / (2 * max(follower_decel, leader_decel))
    tau = settings.tau_s
    standstill = settings.minimum_gap_m
    required = standstill + max(0., tau * follower_speed + follower_speed**2 / (2 * follower_decel) - leader_stop)
    bt = follower_decel * tau
    safe = max(0., sqrt(max(0., bt**2 + 2 * follower_decel * (gap - standstill + leader_stop))) - bt)
    return required, safe


def gap_risk(gap, follower_speed, leader_speed, follower_decel, leader_decel, settings=SETTINGS):
    required, safe = braking_margin(gap, follower_speed, leader_speed, follower_decel, leader_decel, settings)
    return max(clip_unit((required - gap) / required),
               clip_unit((follower_speed - safe) / settings.speed_deficit_scale_mps))


def route_budget(changes, settings=SETTINGS):
    return settings.route_speed_mps * (settings.seconds_per_change * changes + settings.route_buffer_s)


def urgency(distance, changes, settings=SETTINGS):
    if distance is None or changes == 0:
        return 0.
    return clip_unit(1. - distance / (route_budget(changes, settings) + settings.route_start_offset_m))


def route_and_gain(distance, changes, advantage, settings=SETTINGS):
    """Score route preparation and the unclaimed speed advantage on separate scales."""
    route_urgency = urgency(distance, changes, settings) if changes is not None else 0.
    if settings.efficiency_start_m is None:
        efficiency_urgency = route_urgency  # Historical checkpoint evaluation.
    else:
        efficiency_urgency = 0. if distance is None else clip_unit(1. - distance / settings.efficiency_start_m)
    route = -settings.route_weight * route_urgency * min((changes or 0) / 2., 1.)
    gain = -settings.gain_weight * (1. - efficiency_urgency) * clip_unit(advantage / settings.gain_scale_mps)
    return route, gain, route_urgency, efficiency_urgency


def lane_risk(traffic, speed, role, horizon=0., settings=SETTINGS):
    risk = 0.
    for other in getattr(traffic, role):
        if role == "front":
            follower, leader = speed, other.speed
            follower_decel, leader_decel = settings.ego_decel_mps2, settings.traffic_decel_mps2
        else:
            follower, leader = other.speed, speed
            follower_decel, leader_decel = settings.traffic_decel_mps2, settings.ego_decel_mps2
        projected_gap = other.gap - max(0., follower - leader) * horizon
        risk = max(risk, gap_risk(projected_gap, follower, leader, follower_decel, leader_decel, settings))
    return risk


def expected_speed(traffic, limit, speed, settings=SETTINGS):
    if traffic.front_status not in (Status.PRESENT, Status.EMPTY):
        return None
    horizon = settings.speed_horizon_s
    free = min(limit, speed + settings.forecast_accel_mps2 * horizon)
    for other in traffic.front:
        required, _ = braking_margin(other.gap, speed, other.speed,
                                     settings.ego_decel_mps2, settings.traffic_decel_mps2, settings)
        free = min(free, other.speed + max(0., other.gap - required) / horizon)
    return free


def score(scene, settings=SETTINGS):
    """Score current occupancy and compare reachable lane speeds from one state."""
    current = scene.route["current"]
    n = abs(current.signed_changes)
    changes_remaining = n if n < UNREACHABLE_LANE_CHANGES else None
    risks = {role: max(lane_risk(scene.traffic[side], scene.speed, role, settings=settings)
                       for side in scene.occupied) for role in ROLES}
    values = dict(following=-settings.front_weight * risks["front"], rear_following=-settings.rear_weight * risks["rear"],
                  efficiency=settings.speed_weight * min(scene.speed / settings.speed_scale_mps, 1.))
    expected = {}
    eligible = []
    for side in SIDES:
        lane = scene.route[side]
        traffic = scene.traffic[side]
        expected[side] = expected_speed(traffic, lane.limit, scene.speed, settings) if lane.exists else None
        changes = abs(lane.signed_changes)
        if (side == "current" or lane.auxiliary_entry or expected[side] is None
                or not lane.legal or scene.distance is None
                or changes >= UNREACHABLE_LANE_CHANGES or scene.distance < route_budget(changes, settings)
                or lane.lateral_distance < scene.speed * settings.safety_horizon_s):
            continue
        if all(traffic.role(role)[1] in (Status.EMPTY, Status.PRESENT) and
               lane_risk(traffic, scene.speed, role, settings.safety_horizon_s, settings) <= 1e-9 for role in ROLES):
            eligible.append(side)
    best = None
    advantage = 0.
    preferred = []
    if expected["current"] is not None:
        best = max(expected[side] for side in ("current", *eligible))
        advantage = best - expected["current"]
        preferred = [side for side in eligible if expected[side] > expected["current"] + 1e-9]
    route, gain, u_n, u_e = route_and_gain(scene.distance, changes_remaining, advantage, settings)
    values.update(route_preparation=route, speed_gain=gain)
    return values, dict(route_urgency=u_n, efficiency_urgency=u_e, remaining_changes=changes_remaining,
                        attainable_speed_advantage_mps=advantage,
                        distance_to_final_connection_m=scene.distance, occupied=scene.occupied,
                        expected_speed_mps=expected, feasible=eligible, advantages=preferred, best_speed_mps=best,
                        unknown_occupied_roles=sum(scene.traffic[side].role(role)[1] == Status.UNKNOWN
                                                   for side in scene.occupied for role in ROLES))
