"""First-Legal integration and replay for C-Hybrid."""

from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from src.agents.j2_policy import ACTION_SCALE, HYBRID_ACTION_VERSION, LATERAL_ACTIONS, LATERAL_LABELS
from src.envs.control import LANE_CHANGE_EDGES
from src.envs.j2_learning import J2Collector
from src.j2_c_rewards import PredictedOpportunityEnv
from src.j2_first_legal import ACTION_VERSION as LEGAL_ACTION_VERSION, LegalFrame, LegalReplay


REPLAY_EVENTS = ("requested", "submitted", "physical_completed")
REPLAY_FLAGS = (*REPLAY_EVENTS, "candidate_left", "candidate_right")


def legal_intents(due, bounds):
    return (due and bounds[1] == ACTION_SCALE, True, due and bounds[0] == -ACTION_SCALE)


@dataclass(frozen=True)
class HybridFrame(LegalFrame):
    event_flags: dict = field(default_factory=dict, compare=False)

    @property
    def legal_intents(self):
        return legal_intents(self.lateral_mask, self.bounds)

    def check_action(self, lateral):
        if lateral not in LATERAL_ACTIONS or not self.legal_intents[LATERAL_ACTIONS.index(lateral)]:
            raise ValueError("C-Hybrid requires an exact legal categorical intent")


class HybridDomain:

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.j2_world.runtime["action_version"] = HYBRID_ACTION_VERSION

    def decision_frame(self):
        frame = super().decision_frame()
        control = self.control_state("ego")
        # Unknown physical mapping blocks every new directional request in R1.
        # Deduplication and replacement of valid requests stay in the executor.
        admissible = control.road in LANE_CHANGE_EDGES and control.uncertainty_reason is None
        return HybridFrame(frame.observation, frame.lateral_mask, frame.bounds if admissible else (0., 0.))


class HybridEnv(HybridDomain, PredictedOpportunityEnv):
    report_opportunity_candidates = True


class HybridCollector(J2Collector):
    def step(self, frame, raw_action):
        frame.check_action(raw_action[1])
        prior = self.pending
        result = super().step(frame, raw_action)
        info = result.info
        if not result.advanced:
            if any(event["event"] == "completed" for event in info["lateral_control_events"]):
                prior.frame.event_flags["physical_completed"] = True
            return result
        intent = info["lateral_control_intent"]
        if intent["actor_direction"] != int(result.action[1] / ACTION_SCALE):
            raise RuntimeError("C-Hybrid intent differs from the executor request")
        candidates = info.get("opportunity_candidates", ())
        frame.event_flags.update(
            requested=bool(intent["actor_direction"]), submitted=intent["request_id"] is not None,
            physical_completed=any(event["event"] == "completed" for event in info["lateral_control_events"]),
            candidate_left=any(target > source for _, source, target, _ in candidates),
            candidate_right=any(target < source for _, source, target, _ in candidates),
        )
        return result


class HybridReplay(LegalReplay):
    SHAPES = {**LegalReplay.SHAPES, **dict.fromkeys(REPLAY_FLAGS, ())}
    FLAGS = LegalReplay.FLAGS.union(REPLAY_FLAGS)

    def __init__(self, capacity, seed):
        super().__init__(capacity, seed)
        self._counts = Counter()

    def _entry(self, slot):
        due = self.data["lateral_mask"][slot]
        label = LATERAL_LABELS[LATERAL_ACTIONS.index(self.data["action"][slot, 1])] if due else "off_cycle"
        return label, tuple(self.data[event][slot] for event in REPLAY_EVENTS)

    def _count(self, entry, delta):
        label, flags = entry
        self._counts[label, "transitions"] += delta
        for event, flag in zip(REPLAY_EVENTS, flags):
            self._counts[label, event] += delta * int(flag)

    def distribution(self):
        return {label: {name: self._counts[label, name] for name in ("transitions", *REPLAY_EVENTS)}
                for label in (*LATERAL_LABELS, "off_cycle")}

    def add(self, transition):
        frame = transition.frame
        if not isinstance(frame, HybridFrame) or (transition.next_frame is not None
                                                  and not isinstance(transition.next_frame, HybridFrame)):
            raise ValueError("C-Hybrid Replay requires categorical decision frames")
        frame.check_action(transition.action[1])
        slot = self.position
        previous = self._entry(slot) if self.size == self.capacity else None
        super().add(transition)
        if previous is not None:
            self._count(previous, -1)
        for event in REPLAY_FLAGS:
            self.data[event][slot] = frame.event_flags.get(event, False)
        self._count(self._entry(slot), 1)

    def state_dict(self):
        return {**super().state_dict(), "version": 3, "action_version": HYBRID_ACTION_VERSION}

    def load_state_dict(self, state):
        if state.get("version") != 3 or state.get("action_version") != HYBRID_ACTION_VERSION:
            raise ValueError("C-Hybrid requires its own versioned Replay")
        data = state["data"]
        lateral, due, bounds = (data[key].numpy() for key in ("action", "lateral_mask", "bounds"))
        command = lateral[:, 1]
        left = due & (bounds[:, 1] == ACTION_SCALE)
        right = due & (bounds[:, 0] == -ACTION_SCALE)
        if not np.all((command == 0.) | (left & (command == ACTION_SCALE)) | (right & (command == -ACTION_SCALE))):
            raise ValueError("Incompatible categorical actions in C-Hybrid Replay")
        super().load_state_dict({**state, "version": 2, "action_version": LEGAL_ACTION_VERSION})
        self._counts.clear()
        for label, selection in zip((*LATERAL_LABELS, "off_cycle"),
                                    (command > 0., due & (command == 0.), command < 0., ~due)):
            self._counts[label, "transitions"] = int(selection.sum())
            for event in REPLAY_EVENTS:
                self._counts[label, event] = int(np.count_nonzero(selection & self.data[event][:self.size]))
