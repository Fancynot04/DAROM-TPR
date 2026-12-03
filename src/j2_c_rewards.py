"""Paired personal rewards for the paired C-full experiment."""

from copy import deepcopy
from dataclasses import replace

from src.j2_first_legal import LegalDomain, FirstLegalEnv
from src.j2_historical_reward import HISTORICAL_REWARD_PARAMETERS, J2HistoricalRewardEnv, REWARD_CONFIG, REWARD_PROTOCOL
from src.j2_implicit_reward import IMPLICIT_CONFIG, IMPLICIT_REWARD_PARAMETERS, ImplicitRewards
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


ENVIRONMENTS = {NEW: CNewEnv, ORIGINAL: COriginalEnv}
