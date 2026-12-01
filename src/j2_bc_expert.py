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
