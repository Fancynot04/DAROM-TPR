"""Native-inspired scoring used by C-Hybrid-Native and offline rescoring."""

from dataclasses import dataclass
from math import sqrt

from src.envs.j2_native_observation import ROLES, SIDES, Status
from src.envs.route_lane_plan import UNREACHABLE_LANE_CHANGES


VERSION = "j2_c_hybrid_native_v1"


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
    legacy_maneuver_weight: float = 1.


SETTINGS = NativeRewardSettings()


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
    return clip_unit(1. - distance / route_budget(changes, settings))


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
    u = urgency(scene.distance, n, settings) if n < UNREACHABLE_LANE_CHANGES else 0.
    risks = {role: max(lane_risk(scene.traffic[side], scene.speed, role, settings=settings)
                       for side in scene.occupied) for role in ROLES}
    values = dict(following=-settings.front_weight * risks["front"], rear_following=-settings.rear_weight * risks["rear"],
                  efficiency=settings.speed_weight * min(scene.speed / settings.speed_scale_mps, 1.),
                  speed_gain=0., route_preparation=-settings.route_weight * u * min(n / 2., 1.))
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
    preferred = []
    if expected["current"] is not None:
        best = max(expected[side] for side in ("current", *eligible))
        gap = best - expected["current"]
        values["speed_gain"] = -settings.gain_weight * (1. - u) * clip_unit(gap / settings.gain_scale_mps)
        preferred = [side for side in eligible if expected[side] > expected["current"] + 1e-9]
    return values, dict(route_urgency=u, remaining_changes=n if n < UNREACHABLE_LANE_CHANGES else None,
                        distance_to_final_connection_m=scene.distance, occupied=scene.occupied,
                        expected_speed_mps=expected, feasible=eligible, advantages=preferred, best_speed_mps=best,
                        unknown_occupied_roles=sum(scene.traffic[side].role(role)[1] == Status.UNKNOWN
                                                   for side in scene.occupied for role in ROLES))
