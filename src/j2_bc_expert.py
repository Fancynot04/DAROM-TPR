"""Prospective rule requests and the archived c5cc6f evaluation contract."""
from dataclasses import replace

import numpy as np

from src.envs.control import LANE_CHANGE_EDGES
from src.envs.j2_observation import observation_schema, TRAFFIC_SCALE
from src.j2_first_legal import FirstLegalEnv, ACTION_VERSION
from src.j2_implicit_reward import ImplicitRewards, IMPLICIT_CONFIG, IMPLICIT_REWARD_PARAMETERS
from src.j2_nonlinear_reward import NONLINEAR_PROTOCOL, unit_interval

EXPERT = "j2_route_headway_rule_v1"
RULE = dict(target_mps=27., headway_s=1.6, minimum_gap_m=4., speed_gain=.8, gap_gain=.35,
            merge="E75 lane 0 requests left; otherwise follow signed route changes on allowed roads")
TERMINALS = {"Arrived": 10., "Collision": -50., **dict.fromkeys(
    ("Missed Exit", "Timeout", "Stalled", "Emergency Braking"), -40.)}


class PilotRewards(ImplicitRewards):
    remaining_change_cost = .015
    front_ttc_weight = .05

    def before_step(self, conn, ego_id, control, *, execution=None):
        super().before_step(conn, ego_id, control, execution=execution)
        location = self.measurements[ego_id]
        following = self.following_risks[ego_id]
        terms = self.samples[ego_id][0]
        terms["following"] = -self.front_ttc_weight * following["ttc_risk"]
        following["following_reward"] = terms["following"]
        terms["route_preparation"] = -self.remaining_change_cost * location["route_weight"] * location["remaining_lane_changes"]

    def terminal(self, event):
        return TERMINALS[event]

    def efficiency_reward(self, speed):
        return self.protocol.efficiency_weight * unit_interval(speed / self.protocol.efficiency_reference_speed_mps) ** 2


class PilotEnv(FirstLegalEnv):
    reward_version = "j2_first_legal_terminal_c5cc6f"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.reward_tracker = PilotRewards(IMPLICIT_CONFIG, replace(NONLINEAR_PROTOCOL, efficiency_weight=.03, merge_reward=1.))
        self.reward_parameters.update(remaining_change_cost=.015, front_ttc_weight=.05, terminal_rewards=TERMINALS,
                                     stalled={**IMPLICIT_REWARD_PARAMETERS["stalled"], "penalty": -40.})


def contract():
    return dict(schema=observation_schema(), action_version=ACTION_VERSION, action_scale=5.,
                thresholds=[-5/3, 5/3], step_s=.1, lateral_steps=5, duration_s=4.,
                normalization=dict(traffic=list(TRAFFIC_SCALE), history=5., age=20., controls=1.),
                reward=PilotEnv.reward_version)


def expert_request(env, frame):
    """Privileged live inputs produce a prospective request in proposal coordinates."""
    vehicle = env.world.conn.vehicle
    state = env.control_state("ego")
    speed = vehicle.getSpeed("ego")
    leader = vehicle.getLeader("ego", 100.)
    accel = RULE["speed_gain"] * (RULE["target_mps"] - speed)
    if leader and leader[0]:
        accel = min(accel, RULE["speed_gain"] * (vehicle.getSpeed(leader[0]) - speed)
                    + RULE["gap_gain"] * (leader[1] - RULE["minimum_gap_m"] - RULE["headway_s"] * speed))
    direction = 0
    if frame.lateral_mask and state.road in LANE_CHANGE_EDGES:
        pos = env._route_lane_position("ego")
        signed = env.route_lane_plans["ego"].signed_changes.get(pos)
        if signed is None:
            return accel, 0, False
        direction = 1 if state.road == "E75" and pos[1] == 0 else int(np.sign(signed))
    return accel, direction, frame.lateral_mask


EXPERT_V2 = "j2_route_headway_rule_v2"
RULE_V2 = dict(target_mps=27., speed_gain=.8, horizon_s=4., gap_floor_m=5.,
               follow_buffer_s=.65, merge_headway_s=1.1, yield_delta_mps=2.)


def projected_clearance(gap, behind, ahead):
    """Minimum constant-speed clearance over the complete request horizon."""
    return gap - RULE_V2["horizon_s"] * max(0., behind - ahead)


def expert_request_v2(env, frame, *, closing_rear=False):
    vehicle = env.world.conn.vehicle
    speed = vehicle.getSpeed("ego")
    state = env.control_state("ego")
    road = state.road
    lane = vehicle.getLaneIndex("ego")
    pos = env._route_lane_position("ego")
    signed = env.route_lane_plans["ego"].signed_changes.get(pos)
    wanted = 1 if road == "E75" and lane == 0 else int(np.sign(signed or 0))
    active = state.physical_request or (state.request if state.request_phase == "live" else None)
    accel = RULE_V2["speed_gain"] * (min(RULE_V2["target_mps"], vehicle.getAllowedSpeed("ego")) - speed)

    def follow(entry):
        other, gap = entry
        vs = vehicle.getSpeed(other)
        # TraCI leader gaps already exclude minGap. Include a margin for the
        # finite executor response to a changing setAcceleration command.
        gap = max(0., gap - RULE_V2["follow_buffer_s"] * speed)
        safe = vehicle.getFollowSpeed("ego", speed, gap, vs, vehicle.getDecel(other), other)
        return (safe - speed) / .1

    leader = vehicle.getLeader("ego", 150.)
    if leader and leader[0]:
        accel = min(accel, follow(leader))
    # A ramp leader may straddle lane 1 at the downstream merge before
    # getLeader reports it. Anticipate slow, converging ramp traffic.
    if road == "E75" and lane == 1:
        for other, gap in vehicle.getRightLeaders("ego"):
            if gap >= 0 and speed > vehicle.getSpeed(other) + 2.:
                accel = min(accel, follow((other, gap)))
    if road not in LANE_CHANGE_EDGES or not wanted and not active:
        return accel, 0, frame.lateral_mask

    # After a lane-index crossing the old lane can still overlap the Ego.
    direction = wanted
    if active:
        if active.request_road != road:
            return accel, 0, frame.lateral_mask
        direction = active.direction if lane == active.source_lane else -active.direction
    if (direction > 0 and frame.bounds[1] != 5 or direction < 0 and frame.bounds[0] != -5):
        return accel, 0, frame.lateral_mask
    fronts = vehicle.getLeftLeaders("ego") if direction > 0 else vehicle.getRightLeaders("ego")
    rears = vehicle.getLeftFollowers("ego") if direction > 0 else vehicle.getRightFollowers("ego")
    clear = True
    for other, gap in fronts:
        ahead = vehicle.getSpeed(other)
        clear &= projected_clearance(gap, speed, ahead) > RULE_V2["gap_floor_m"] + speed * RULE_V2["merge_headway_s"]
        if active or gap >= 0 and not clear:
            # Prepare a slot behind this leader and track it through the crossing.
            accel = min(accel, follow((other, gap)) if active else
                        max(-2., .8 * (ahead - RULE_V2["yield_delta_mps"] - speed)))
    for other, gap in rears:
        behind = vehicle.getSpeed(other)
        rear_clear = projected_clearance(gap, behind, speed) > RULE_V2["gap_floor_m"] + behind * RULE_V2["merge_headway_s"]
        closing = behind > speed and gap <= (behind - speed) * RULE_V2["horizon_s"]
        if not rear_clear and not active and (closing or not closing_rear):
            # Let the adjacent vehicle pass, while continuing on the through lane.
            accel = min(accel, max(-2., .8 * (behind - RULE_V2["yield_delta_mps"] - speed)))
        clear &= rear_clear
    return accel, wanted if clear and not active and frame.lateral_mask else 0, frame.lateral_mask and signed is not None


def closing_rear_request(env, frame):
    return expert_request_v2(env, frame, closing_rear=True)


EXPERTS = {
    "v1": (EXPERT, RULE, expert_request),
    "v2": (EXPERT_V2, RULE_V2, expert_request_v2),
    "v2-closing-rear": (EXPERT_V2 + "_closing_rear", dict(RULE_V2, rear_yield="closing within request horizon"),
                        closing_rear_request),
}
