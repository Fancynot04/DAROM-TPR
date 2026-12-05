"""Snapshot-relative traffic and route features for C-Hybrid-Native."""

from dataclasses import dataclass
from enum import IntEnum
from math import hypot, isfinite

import numpy as np
from traci.constants import INVALID_DOUBLE_VALUE

from src.geometry import driving_axes, world_velocity
from .j2_driving_samples import sample
from .route_lane_plan import UNREACHABLE_LANE_CHANGES


VERSION = "j2_native_roles_v1"
SIDES = ("current", "left", "right")
ROLES = ("front", "rear")
FORWARD_RANGE_M = 120.
REAR_RANGE_M = 50.
MAX_NEIGHBORS = 30
OTHER_COUNT = MAX_NEIGHBORS - len(SIDES) * len(ROLES)
EGO_FIELDS = ("d3_entry_m", "primary_lane_index", "speed_mps", "acceleration_mps2",
              "route_index", "internal_lane", "distance_to_final_connection_m")
LANE_FIELDS = ("exists", "legal_direction", "signed_required_changes", "lateral_distance_available_m",
               "next_lane_mask", "speed_limit_mps")
PACKET_FIELDS = ("sample_route_index", "sample_lane_index", "sample_internal_lane", "sample_ego_speed_mps")
ROLE_FIELDS = ("bumper_gap_m", "relative_speed_mps", "status")
OTHER_FIELDS = ("forward_m", "left_m", "relative_forward_speed_mps", "valid")
LIVE_DIM = len(EGO_FIELDS) + len(SIDES) * len(LANE_FIELDS)
PACKET_START = LIVE_DIM
ROLE_START = PACKET_START + len(PACKET_FIELDS)
OTHER_START = ROLE_START + len(SIDES) * len(ROLES) * len(ROLE_FIELDS)
TRAFFIC_DIM = OTHER_START + OTHER_COUNT * len(OTHER_FIELDS)
TRAFFIC_SCALE = ((1000., 5., 30., 5., 4., 1., 1000.) + (1., 1., 6., 1000., 63., 30.) * len(SIDES)
                 + (4., 5., 1., 30.) + (120., 30., 3.) * (len(SIDES) * len(ROLES))
                 + (120., 20., 30., 1.) * OTHER_COUNT)


class Status(IntEnum):
    UNKNOWN = 0
    ABSENT_LANE = 1
    EMPTY = 2
    PRESENT = 3


def schema_fields():
    return {
        "ego": list(EGO_FIELDS), "lane_order": list(SIDES), "lane_fields": list(LANE_FIELDS),
        "traffic_packet": list(PACKET_FIELDS), "role_order": list(ROLES), "role_fields": list(ROLE_FIELDS),
        "role_status": {item.name.lower(): int(item) for item in Status},
        "other_count": OTHER_COUNT, "other_fields": list(OTHER_FIELDS),
        "other_frame": "ego_pose_at_capture", "role_frame": "ego_lane_at_capture",
        "sample_time": "simulation_time_minus_age_steps",
    }


def _finite(*values):
    return all(value is not None and value != INVALID_DOUBLE_VALUE and isfinite(value) for value in values)


@dataclass(frozen=True)
class Neighbor:
    vehicle_id: str
    gap: float
    speed: float


@dataclass(frozen=True)
class LaneTraffic:
    front: tuple[Neighbor, ...] = ()
    rear: tuple[Neighbor, ...] = ()
    front_status: Status = Status.UNKNOWN
    rear_status: Status = Status.UNKNOWN

    def role(self, name):
        entries, status = getattr(self, name), getattr(self, f"{name}_status")
        return min(entries, key=lambda item: (item.gap, item.vehicle_id), default=None), status


@dataclass(frozen=True)
class RouteLane:
    exists: bool = False
    legal: bool = False
    signed_changes: int = UNREACHABLE_LANE_CHANGES
    lateral_distance: float = 0.
    next_lane_mask: int = 0
    limit: float = 0.
    auxiliary_entry: bool = False

    def features(self):
        return (self.exists, self.legal, self.signed_changes, self.lateral_distance,
                self.next_lane_mask, self.limit)


@dataclass(frozen=True)
class Scene:
    route: dict[str, RouteLane]
    traffic: dict[str, LaneTraffic]
    occupied: tuple[str, ...]
    distance: float | None
    speed: float
    ego: tuple
    packet: tuple
    other: tuple = ()

    def encode(self):
        features = [*self.ego]
        for side in SIDES:
            features.extend(self.route[side].features())
        features.extend(self.packet)
        for side in SIDES:
            for role in ROLES:
                neighbor, status = self.traffic[side].role(role)
                if status == Status.PRESENT:
                    features.extend((neighbor.gap, neighbor.speed - self.speed, status))
                else:
                    features.extend((0., 0., status))
        for entry in self.other:
            features.extend(entry)
        features.extend([0.] * ((OTHER_COUNT - len(self.other)) * len(OTHER_FIELDS)))
        return np.asarray(features, dtype=np.float32)


class NativeRoadContext:
    def __init__(self, network, plan, split):
        self.network = network
        self.plan = plan
        self.split = split

    def describe(self, ego):
        road, index, lane = ego["road"], ego["route_index"], ego["lane"]
        node = tuple(ego["route_node"]) if ego["route_node"] is not None else None
        lane_id = ego["lane_id"]
        valid = self.split.start.get((index, lane_id))
        distance = self.split.remaining(index, lane_id, ego["lane_position_m"]) if valid is not None else None
        internal = road.startswith(":")
        neighbors = self.plan.lateral_neighbors.get(node, ()) if not internal else ()
        lanes = self.network.lanes.get(road, {})
        route = {}
        for side, offset in zip(SIDES, (0, 1, -1)):
            target = lane + offset
            attributes = lanes.get(target)
            if attributes is None:
                route[side] = RouteLane()
                continue
            candidate = node if offset == 0 else (index, target) if not internal else None
            legal = (candidate is not None and candidate in self.plan.signed_changes if offset == 0
                     else candidate in neighbors)
            lane_key = index, attributes["id"]
            links = self.plan.passage_links.get(lane_key, {})
            downstream = {connection[0] for connection in links}
            if lane_key in self.plan.internal_connections:
                downstream.add(self.plan.internal_connections[lane_key][1])
            next_mask = sum(1 << int(value.rsplit("_", 1)[1]) for value in downstream)
            # Connection masks refer to lane indices on the next route edge.
            lateral_distance = (min(distance, max(0., float(attributes["length"]) - ego["lane_position_m"]))
                                if not internal and distance is not None and (legal if offset else neighbors) else 0.)
            route[side] = RouteLane(True, legal, self.plan.signed_changes.get(candidate, UNREACHABLE_LANE_CHANGES),
                                    lateral_distance, next_mask, float(attributes["speed"]),
                                    attributes["id"] == "E75_0")
        half_width = ego.get("lane_width_m", float(lanes[lane].get("width", 3.2))) / 2
        body_half_width = ego.get("width_m", 1.8) / 2
        position = ego["lateral_position_m"]
        occupied = ("current",) + tuple(side for side, edge in (("left", position), ("right", -position))
                                         if route[side].exists and edge + body_half_width > half_width + 1e-3)
        return route, occupied, distance


def _lane_traffic(info, cars, in_range=None, supplemental=None):
    if not info["exists"]:
        return LaneTraffic(front_status=Status.ABSENT_LANE, rear_status=Status.ABSENT_LANE)
    values = {}
    for role in ROLES:
        measurements = info[role]
        unknown = measurements is None
        entries = dict((supplemental or {}).get(role, {}))
        for row in measurements or ():
            other = row["vehicle_id"]
            if in_range is not None and other not in in_range:
                continue
            car = cars.get(other)
            if car is None or not _finite(row["net_gap_m"], car["speed_mps"]):
                unknown = True
                continue
            entries[other] = Neighbor(other, row["net_gap_m"], car["speed_mps"])
        values[role] = tuple(entries.values())
        values[f"{role}_status"] = Status.UNKNOWN if unknown else Status.PRESENT if entries else Status.EMPTY
    return LaneTraffic(**values)


def scene_from_trace(frame, context, *, pool=None, extra=None):
    """Build a scene from current measurements or the archived J2 telemetry."""
    ego = frame.get("ego")
    if ego is None:
        return None
    route, occupied, distance = context.describe(ego)
    traffic = {side: _lane_traffic(frame["lanes"][side], frame["vehicles"], pool,
                                   (extra or {}).get(side)) for side in SIDES}
    speed = ego["speed_mps"]
    is_internal = ego["road"].startswith(":")
    packet = ego["route_index"], ego["lane"], is_internal, speed
    features = (ego["distance_d3_entry_m"] if ego["distance_d3_entry_m"] is not None else -1.,
                ego["lane"], speed, ego["acceleration_mps2"], ego["route_index"], is_internal,
                -1. if distance is None else distance)
    used = {neighbor.vehicle_id for lane in traffic.values() for role in ROLES
            for neighbor, status in (lane.role(role),) if status == Status.PRESENT}
    other = ()
    if pool is not None:
        candidates = sorted((value for key, value in pool.items() if key not in used),
                            key=lambda value: (value[0], value[1]))
        other = tuple(value[2] for value in candidates[:OTHER_COUNT])
    return Scene(route, traffic, occupied, distance, speed, features, packet, other)


def capture_scene(env, context):
    """Read the traffic once per control step, then freeze all packet fields together."""
    frame = sample(env, adjacent_internal=True)
    ego = frame["ego"]
    vehicle = env.world.conn.vehicle
    ego["width_m"] = vehicle.getWidth("ego")
    ego["lane_width_m"] = env.world.conn.lane.getWidth(ego["lane_id"])
    forward, left = driving_axes(vehicle.getAngle("ego"))
    ego_x, ego_y = ego["xy_m"]
    local_lanes = {info["lane_id"]: side for side, info in frame["lanes"].items() if info["lane_id"]}
    local = {side: {role: {} for role in ROLES} for side in SIDES}
    pool = {}
    known = frame["vehicles"]
    for other in vehicle.getIDList():
        if other == "ego":
            continue
        x, y = vehicle.getPosition(other)
        dx, dy = x - ego_x, y - ego_y
        longitudinal = dx * forward[0] + dy * forward[1]
        radius = hypot(dx, dy)
        if radius > (FORWARD_RANGE_M if longitudinal > 0. else REAR_RANGE_M):
            continue
        car = known.get(other)
        speed = car["speed_mps"] if car else vehicle.getSpeed(other)
        directed_speed = float(world_velocity(speed, vehicle.getAngle(other)) @ forward)
        lateral = dx * left[0] + dy * left[1]
        pool[other] = (radius, other, (longitudinal, lateral, directed_speed - ego["speed_mps"], 1.))
        lane_id = car["lane_id"] if car else vehicle.getLaneID(other)
        side = local_lanes.get(lane_id)
        if side is None:
            continue
        along = car["lane_position_m"] if car else vehicle.getLanePosition(other)
        delta = along - ego["lane_position_m"]
        role = "front" if delta >= 0. else "rear"
        length = (car["length_m"] if car else vehicle.getLength(other)) if role == "front" else ego["length_m"]
        local[side][role][other] = Neighbor(other, abs(delta) - length, speed)
    return scene_from_trace(frame, context, pool=pool, extra=local)
