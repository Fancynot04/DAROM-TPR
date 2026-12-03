from types import SimpleNamespace

import pytest

from src.envs.control import parse_action
from src.j2_mcts import FALLBACK, Node, SearchConfig, advance_macro, select_root


def test_bounded_cost_ranks_arrival_above_reachable_and_failed_rollouts():
    settings = SearchConfig()
    scores = [
        settings.score(6., "Arrived")[0],
        settings.score(6., None, 200., 0, 100.)[0],
        settings.score(6., None, 200., 2, 30., .25)[0],
        settings.score(6., "Missed Exit")[0],
    ]
    assert scores == pytest.approx([.994, .4463703704, .3676203704, -1.])
    assert all(a > b for a, b in zip(scores, scores[1:]))


def test_root_filters_only_hard_failures_proven_inside_the_first_macro():
    common = (-2., 0.)
    alternate = (1., 0.)
    root = Node(children={common: Node(visits=3, total_value=-2.), alternate: Node(visits=2, total_value=1.)})
    root.children[common].later_failures["Collision"] = 2
    assert select_root(root) == (common, None)
    root.children[common].first_macro_failures["Collision"] = 1
    assert select_root(root) == (alternate, None)
    root.children[alternate].first_macro_failures["Missed Exit"] = 1
    assert select_root(root) == (FALLBACK, "all_visited_rejected")


class Collector:
    def __init__(self, stop=None, before_action=False):
        self.actions = []
        self.stop = stop
        self.before_action = before_action
        self.env = SimpleNamespace(control_state=lambda ego: SimpleNamespace(lateral_decision_due=True),
                                   decision_frame=self.decision_frame)

    def decision_frame(self):
        return SimpleNamespace(observation=SimpleNamespace(simulation_time=123.))

    def step(self, frame, raw):
        self.actions.append(raw)
        terminal = self.stop == len(self.actions)
        return SimpleNamespace(advanced=not terminal or not self.before_action, done=terminal, info=dict(
            terminal_reason="Missed Exit" if terminal else None, simulation_time=123.1,
        ))


@pytest.mark.parametrize("lateral,direction", [(-5., -1), (0., 0), (5., 1)])
def test_macro_sends_lateral_once_and_longitudinal_at_every_microstep(lateral, direction):
    collector = Collector()
    history = []
    steps, terminal = advance_macro(collector, (-2., lateral), history=history)
    assert steps == 5 and terminal is None
    assert collector.actions == history == [(-2., lateral)] + [(-2., 0.)] * 4
    assert [parse_action(action)[1] for action in history] == [direction, 0, 0, 0, 0]


def test_macro_counts_only_real_advances_on_pre_action_terminal():
    collector = Collector(stop=3, before_action=True)
    history = []
    steps, terminal = advance_macro(collector, (-2., 0.), history=history)
    assert steps == len(history) == 2
    assert len(collector.actions) == 3
    assert terminal["reason"] == "Missed Exit"
    assert terminal["before_action"]
    assert terminal["effective_time"] == 123.
