"""Paired personal rewards for the paired C-full experiment."""

from collections import Counter
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from math import floor, isfinite

from src.envs.j2_driving_samples import sample
from src.j2_first_legal import LegalDomain, FirstLegalEnv
from src.j2_historical_reward import HISTORICAL_REWARD_PARAMETERS, J2HistoricalRewardEnv, REWARD_CONFIG, REWARD_PROTOCOL
from src.j2_implicit_reward import IMPLICIT_CONFIG, IMPLICIT_REWARD_PARAMETERS, ImplicitRewards, SplitDistance
from src.j2_nonlinear_reward import NONLINEAR_PROTOCOL, unit_interval
from src.rewards.masac import MASACRewards


NEW = "j2_first_legal_terminal_c5cc6f"
ORIGINAL = "j2_c_original_2183b2_v1"
PERSONAL = replace(REWARD_CONFIG, route_preparation=False)
NEW_PROTOCOL = replace(NONLINEAR_PROTOCOL, efficiency_weight=.03, merge_reward=1.)
TERMINALS = {"Arrived": 10., "Collision": -50., "Missed Exit": -40., "Stalled": -40.,
             "Emergency Braking": -40., "Timeout": -40.}
PARAMETERS = {
    NEW: {**IMPLICIT_REWARD_PARAMETERS, "front_ttc_weight": .05, "remaining_change_cost": .015,
          "terminal_rewards": TERMINALS, "stalled": {**HISTORICAL_REWARD_PARAMETERS["stalled"], "penalty": -40.}},
    ORIGINAL: dict(reference="2183b2", commit=HISTORICAL_REWARD_PARAMETERS["baseline_source"],
                   lane_change_accounting="historical_pending_change_peak", stalled=HISTORICAL_REWARD_PARAMETERS["stalled"]),
}


class OriginalPersonalRewards(MASACRewards):
    """Use 2183b2's reward-side maneuver lifetime with the actual submitted command."""

    def before_step(self, conn, ego_id, control, *, execution=None):
        super().before_step(conn, ego_id, control)

    def after_step(self, conn, ego_id, on_road, needs_merge, terminal_event=None, **kwargs):
        return super().after_step(conn, ego_id, on_road, needs_merge, terminal_event)

    def finish_execution(self, events):
        # end_change already settles the reward timeline when the Ego terminates.
        pass


class NewPersonalRewards(ImplicitRewards):
    parameters = PARAMETERS[NEW]

    def terminal(self, event):
        return TERMINALS[event]

    def efficiency_reward(self, speed):
        return self.protocol.efficiency_weight * unit_interval(speed / self.protocol.efficiency_reference_speed_mps) ** 2


class CNewEnv(FirstLegalEnv):
    reward_version = NEW

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.reward_parameters = deepcopy(PARAMETERS[NEW])
        self.reward_tracker = NewPersonalRewards(IMPLICIT_CONFIG, NEW_PROTOCOL)


class COriginalEnv(LegalDomain, J2HistoricalRewardEnv):
    reward_version = ORIGINAL

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.reward_parameters = deepcopy(PARAMETERS[ORIGINAL])
        self.route_preparation = None
        self.reward_tracker = OriginalPersonalRewards(PERSONAL, REWARD_PROTOCOL)


OPPORTUNITY = "j2_c_original_safe2_opportunity_v1"
PARAMETERS[OPPORTUNITY] = {
    **PARAMETERS[ORIGINAL], "following_multiplier": 2., "lane_change_weight": 1.,
    "missed_window_cost": .2, "minimum_due_frames": 3, "screen": "7a2930_main_v1",
}


PREDICTED_OPPORTUNITY = "j2_c_original_safe2_predicted_opportunity_v2"


@dataclass(frozen=True)
class ObstructionPrediction:
    horizon_s: float = 5.
    step_s: float = .5
    acceleration_mps2: float = 1.5
    target_speed_mps: float = 30.

    def __post_init__(self):
        values = asdict(self).values()
        if not all(isfinite(value) and value > 0 for value in values) or self.step_s > self.horizon_s:
            raise ValueError("Invalid obstruction forecast parameters")


PREDICTION = ObstructionPrediction()
PREDICTED_SPEED_REFERENCE_MPS = 30.
PARAMETERS[PREDICTED_OPPORTUNITY] = {
    **PARAMETERS[OPPORTUNITY], "speed_reference_mps": PREDICTED_SPEED_REFERENCE_MPS, "missed_window_cost": 1.,
    "obstruction_prediction": asdict(PREDICTION),
}



def near_gap_threshold(speed, leader_speed):
    return 4 + 1.5 * speed + 4 * max(0., speed - leader_speed)


def obstruction_time(gap, speed, leader_speed, road_limit, prediction=PREDICTION):
    """Return the first sampled time satisfying the existing near-gap test."""
    if gap <= near_gap_threshold(speed, leader_speed):
        return 0.
    if not isfinite(road_limit) or road_limit <= 0.:
        return None
    target = min(prediction.target_speed_mps, road_limit)
    acceleration = prediction.acceleration_mps2
    accelerating_for = max(0., target - speed) / acceleration
    for tick in range(1, floor(prediction.horizon_s / prediction.step_s + 1e-9) + 1):
        time = tick * prediction.step_s
        accelerating = min(time, accelerating_for)
        predicted_speed = speed + acceleration * accelerating
        ego_distance = speed * accelerating + .5 * acceleration * accelerating ** 2
        ego_distance += predicted_speed * (time - accelerating)
        predicted_gap = gap + leader_speed * time - ego_distance
        if predicted_gap <= near_gap_threshold(predicted_speed, leader_speed):
            return time
    return None


def efficiency_windows(frame, geometry, *, obstruction=None):
    """Screen legal adjacent lanes using the archived 7a2930 constant-speed projection."""
    ego = frame["ego"]
    if not ego or not ego["settled"]:
        return set()
    road, lane, speed = ego["road"], ego["lane"], ego["speed_mps"]
    front = frame["lanes"]["current"]["front"]
    if not front:
        return set()
    lead = front[0]
    car = frame["vehicles"].get(lead["vehicle_id"])
    gap = lead["net_gap_m"]
    if not car or gap is None or car["lane_id"] != ego["lane_id"]:
        return set()
    slow = car["speed_mps"]
    if slow > 25:
        return set()
    if gap > near_gap_threshold(speed, slow) and (obstruction is None or obstruction(gap, speed, slow) is None):
        return set()
    distance = geometry.remaining(ego["route_index"], ego["lane_id"], ego["lane_position_m"])
    windows = set()
    for side in ("left", "right"):
        target = frame["lanes"][side]
        if not target["legal_lateral_neighbor"] or target["front"] is None or target["rear"] is None:
            continue
        target_lane = target["index"]
        if road == "E75" and target_lane == 0:
            continue  # Auxiliary entry lane is outside the mainline efficiency objective.
        required = max(0, target_lane - int(road == "E75"))
        if distance < (required + 1) * 4 * max(10., speed) + 25:
            continue
        expected = 28.
        for role in ("front", "rear"):
            for entry in target[role]:
                neighbor = frame["vehicles"].get(entry["vehicle_id"])
                gap = entry["net_gap_m"]
                if not neighbor or gap is None or neighbor["lane_id"] != target["lane_id"]:
                    expected = 0.
                    break
                other = neighbor["speed_mps"]
                closing = speed - other if role == "front" else other - speed
                if gap - 4 * max(0., closing) < 3 + .8 * (speed if role == "front" else other):
                    expected = 0.
                    break
                if role == "front":
                    expected = min(expected, other + max(0., gap - 4 - 1.5 * speed) / 10)
        if expected >= slow + 2.:
            windows.add((road, lane, target_lane, car["id"]))
    return windows


class EfficiencyWindows:
    def __init__(self, *, missed_window_cost=PARAMETERS[OPPORTUNITY]["missed_window_cost"]):
        self.missed_window_cost = missed_window_cost
        self.active = {}
        self.counts = Counter()

    def update(self, candidates, exempt, direction):
        missed = 0
        for key in self.active.keys() - candidates:
            length, kept = self.active.pop(key)
            if length >= PARAMETERS[OPPORTUNITY]["minimum_due_frames"]:
                if kept:
                    missed += 1
                self.counts["missed" if kept else "responded_or_active"] += 1
        for key in candidates:
            length, kept = self.active.get(key, (0, True))
            self.active[key] = length + 1, kept and direction == 0 and key[:3] not in exempt
            if length + 1 == PARAMETERS[OPPORTUNITY]["minimum_due_frames"]:
                self.counts["confirmed"] += 1
        return -self.missed_window_cost * missed


class SafeOpportunityRewards(OriginalPersonalRewards):
    def __init__(self, protocol=REWARD_PROTOCOL):
        super().__init__(replace(PERSONAL, lane_change_weight=1.), protocol)
        self.components += ("missed_opportunity",)

    def before_step(self, conn, ego_id, control, **kwargs):
        super().before_step(conn, ego_id, control, **kwargs)
        values = self.samples[ego_id][0]
        for key in ("following", "rear_following"):
            values[key] *= 2
            self.following_risks[ego_id][key + "_reward"] = values[key]


class SafeOpportunityEnv(COriginalEnv):
    reward_version = OPPORTUNITY
    protocol = REWARD_PROTOCOL
    report_opportunity_candidates = False

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.reward_tracker = SafeOpportunityRewards(self.protocol)
        self.reward_parameters = deepcopy(PARAMETERS[self.reward_version])

    def reset(self, seed=None):
        self.windows = EfficiencyWindows(missed_window_cost=self.reward_parameters["missed_window_cost"])
        result = super().reset(seed)
        self.geometry = SplitDistance(self.lane_network, self.route_lane_plans["ego"])
        return result

    def step(self, actions):
        state = self.control_state("ego")
        candidates = set()
        if (state and state.lateral_decision_due and "ego" in self.reward_tracker.merged
                and state.road in ("E75", "E76", "E77") and state.physical_phase != "unknown"):
            candidates = self.screen_opportunities(sample(self))
        result = super().step(actions)
        _, rewards, terminated, truncated, infos = result
        info = infos["ego"]
        intent = info["lateral_control_intent"]
        penalty = 0.
        if intent and intent["lateral_decision_due"]:
            exempt = {(req.road, req.source_lane, req.target_lane) for req in
                      (state.request if state.request_phase == "live" else None, state.physical_request)
                      if req and req.mapping_valid}
            penalty = self.windows.update(candidates, exempt, intent["actor_direction"])
            if self.report_opportunity_candidates:
                info["opportunity_candidates"] = sorted(candidates)
        if terminated["ego"] or truncated["ego"]:
            penalty += self.windows.update(set(), set(), 0)
        info["reward_components"]["missed_opportunity"] += penalty
        self.reward_tracker.totals["ego"]["missed_opportunity"] += penalty
        rewards["ego"] += penalty
        return result

    def screen_opportunities(self, frame):
        return efficiency_windows(frame, self.geometry)

    def reward_summary(self):
        result = super().reward_summary()
        result["implicit_driving_metrics"] = {"efficiency_windows": dict(self.windows.counts)}
        return result


class PredictedOpportunityEnv(SafeOpportunityEnv):
    OBS_FORWARD_RADIUS_M = 120.
    PRIORITIZE_OWN_LANE_LEADER = True
    reward_version = PREDICTED_OPPORTUNITY
    protocol = replace(REWARD_PROTOCOL, efficiency_reference_speed_mps=PREDICTED_SPEED_REFERENCE_MPS)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.prediction = ObstructionPrediction(**self.reward_parameters["obstruction_prediction"])
        self.j2_world.runtime["neighbor_observation"] = {
            "forward_radius_m": self.OBS_FORWARD_RADIUS_M,
            "rear_radius_m": self.OBS_RADIUS_M,
            "maximum_neighbors": self.OBS_SHAPE[0] - 1,
            "prioritize_own_lane_leader": self.PRIORITIZE_OWN_LANE_LEADER,
        }

    def screen_opportunities(self, frame):
        if frame["ego"] is None:
            return set()

        def predict(gap, speed, leader_speed):
            limit = self.world.conn.lane.getMaxSpeed(frame["ego"]["lane_id"])
            return obstruction_time(gap, speed, leader_speed, limit, self.prediction)

        return efficiency_windows(frame, self.geometry, obstruction=predict)


ENVIRONMENTS = {
    NEW: CNewEnv, ORIGINAL: COriginalEnv, OPPORTUNITY: SafeOpportunityEnv,
    PREDICTED_OPPORTUNITY: PredictedOpportunityEnv,
}
