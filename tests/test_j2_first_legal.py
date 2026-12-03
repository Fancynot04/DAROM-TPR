from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src.agents.j2_policy import PolicySample
from src.agents.j2_replay import J2Replay, Transition
from src.agents.j2_sac import J2SAC
from src.envs.control import parse_action
from src.envs.j2_observation import J2ObservationSnapshot
from src.j2_first_legal import LegalFrame, LegalReplay, lateral_bounds, map_proposal, map_sample
from src.j2_training import policy_action, warmup_action


@pytest.fixture(scope="module", autouse=True)
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def frame(bounds, step=0):
    obs, critic = np.zeros(139, np.float32), np.zeros(98, np.float32)
    obs[-1] = critic[-1] = step % 5 / 5
    return LegalFrame(J2ObservationSnapshot(step, step * .1, 0, obs, critic), step % 5 == 0, bounds)


@pytest.mark.parametrize("left,right", [(False, False), (False, True), (True, False), (True, True)])
def test_static_support_and_warmup(left, right):
    lower, upper = -5 + 10 / 3, -5 + 20 / 3
    assert [parse_action((0., x))[1] for x in (np.nextafter(lower, -np.inf), lower,
                                                np.nextafter(upper, -np.inf), upper)] == [-1, 0, 0, 1]
    f = frame(lateral_bounds(left, right))
    rng = np.random.default_rng(21)
    for x in [-5., -4.5, -3., lower, 0., upper, 3., 4.5, 5.]:
        action = map_proposal(f, np.array((2., x)))
        assert action[0] == 2.
        expected = x if (left if x >= 0 else right) else x * ((5/3 - .0001)/5 if left or right else 0.)
        assert action[1] == pytest.approx(expected)
    for _ in range(4096):
        x = warmup_action(rng, f)
        direction = parse_action(x)[1]
        assert direction == 0 or (left if direction > 0 else right)


def test_piecewise_derivative_and_density():
    lat = torch.tensor([-4., 0., 3., -5., 5., 2.], requires_grad=True)
    raw = torch.stack((lat.new_ones(len(lat)), lat), dim=1)
    bounds = torch.tensor([lateral_bounds(True, False)] * 3 + [lateral_bounds(False, True)] * 2 + [(0., 0.)])
    active = bounds[:, 1] > bounds[:, 0]
    sample = map_sample(PolicySample(raw, raw, raw * 0 - .5), active, bounds)
    slope = torch.tensor([(5/3-.0001)/5, 1., 1., 1., (5/3-.0001)/5, 0.])
    torch.testing.assert_close(sample.action[:, 1], lat * slope)
    torch.testing.assert_close(sample.log_prob_by_dim[active, 1], -.5 - slope[active].log())
    assert sample.log_prob_by_dim[-1, 1] == 0
    assert torch.isfinite(sample.log_prob).all()
    sample.action.sum().backward()
    torch.testing.assert_close(lat.grad, slope)


@pytest.mark.parametrize("variant", ["A", "B", "C-context", "C-full"])
def test_actor_and_target_support_and_effective_dof(variant):
    torch.manual_seed(5)
    trainer = J2SAC(variant)
    domains = [lateral_bounds(*flags) for flags in [(True, False), (False, True), (True, True), (False, False)]]
    bounds = torch.tensor(domains * 256)
    batch = {k: torch.zeros((len(bounds), *shape), dtype=torch.bool if k in J2Replay.FLAGS else torch.float32)
             for k, shape in J2Replay.SHAPES.items()}
    batch['lateral_mask'].fill_(True)
    batch['next_lateral_mask'].fill_(True)
    batch.update(bounds=bounds, next_bounds=bounds.roll(1, 0))
    for domain in domains:
        f = frame(domain)
        for deterministic in (True, False):
            a = policy_action(trainer.actor, f, 'cpu', deterministic=deterministic)
            assert domain[0] <= a[1] <= domain[1]
    captured = []
    trainer.target_critic.register_forward_pre_hook(lambda _, args: captured.append(args[1][:, 1]))
    assert torch.isfinite(trainer.td_target(batch)).all()
    assert ((captured[0] >= batch['next_bounds'][:, 0]) & (captured[0] <= batch['next_bounds'][:, 1])).all()
    sample, active = trainer._policy_sample(batch['actor_obs'], batch['lateral_mask'], bounds)
    for i, domain in enumerate(domains):
        f = frame(domain)
        proposals = np.random.default_rng(512).uniform(-5, 5, size=(100, 2)).astype(np.float32)
        values = torch.from_numpy(proposals)
        expected = map_sample(PolicySample(values, values, values * 0), active[i].expand(100),
                              bounds[i].expand(100, 2)).action
        assert torch.equal(expected, torch.from_numpy(np.stack([map_proposal(f, x) for x in proposals])))
    assert active.sum() == 768
    assert ((sample.action[:, 1] >= bounds[:, 0]) & (sample.action[:, 1] <= bounds[:, 1])).all()
    batch = {k: v[:8].clone() for k, v in batch.items()}
    batch['bounds'].zero_()
    stats = trainer.update(batch)
    assert stats['lat_output_grad_norm'] == stats['lateral_batch_count'] == 0
    assert stats['lat_entropy'] is None
    assert min(stats[k] for k in ('alpha_grad_norm', 'lon_output_grad_norm', 'critic_grad_norm')) > 0


@pytest.mark.parametrize("variant", ["A", "B"])
def test_full_domain_update_exactly_original(variant):
    trainers = []
    for _ in range(2):
        torch.manual_seed(18)
        trainers.append(J2SAC(variant))
    batch = {k: torch.zeros((8, *shape), dtype=torch.bool if k in J2Replay.FLAGS else torch.float32)
             for k, shape in J2Replay.SHAPES.items()}
    batch['lateral_mask'][1::2] = True
    batch['next_lateral_mask'][::2] = True
    torch.manual_seed(42)
    original = trainers[0].update(batch)
    bounds = torch.tensor([[-5., 5.]] * 8)
    torch.manual_seed(42)
    assert original == trainers[1].update({**batch, "bounds": bounds, "next_bounds": bounds})
    for name in ('actor', 'critic', 'target_critic'):
        for x, y in zip(getattr(trainers[0], name).parameters(), getattr(trainers[1], name).parameters()):
            assert torch.equal(x, y)


def test_replay_roundtrip_and_domain_isolation():
    f, n = frame(lateral_bounds(True, False)), frame(lateral_bounds(False, True), 1)
    replay = LegalReplay(2, 5)
    a = map_proposal(f, np.array([1., -4.], np.float32))
    replay.add(Transition(f, a, 0., n, truncated=True))
    replay.add(Transition(n, np.zeros(2), 1., None, terminated=True))
    stored = replay.state_dict()
    restored = LegalReplay(2, 7)
    restored.load_state_dict(stored)
    np.testing.assert_array_equal(restored.data["action"][0], a)
    np.testing.assert_array_equal(restored.data["bounds"][0], np.float32(f.bounds))
    np.testing.assert_array_equal(restored.data["next_bounds"], np.float32([n.bounds, (0., 0.)]))
    old = J2Replay(2, 1)
    with pytest.raises(ValueError):
        old.load_state_dict(stored)
    with pytest.raises(ValueError):
        restored.load_state_dict(old.state_dict())
    with pytest.raises(ValueError, match="exceeds"):
        restored.add(Transition(f, np.array([0., -5.]), 1., n))


def test_common_success_pairing():
    from src.j2_paired_evaluate import common_arrivals
    rows = [dict(tier="medium", variant=v, seed=i, terminal=t, travel_time_s=x, mean_speed_mps=y)
            for i, v, t, x, y in [(2, "A", "Collision", None, 11), (1, "A", "Arrived", 90, 20),
                                  (1, "B", "Arrived", 100, 18), (2, "B", "Arrived", 70, 30)]]
    assert common_arrivals(rows)["medium"] == {
        "count": 1, "per_seed_B_minus_A": [{"seed": 1, "mean_speed_mps": -2, "travel_time_s": 10}],
        "mean_B_minus_A": {"mean_speed_mps": -2, "travel_time_s": 10}}
    assert common_arrivals([rows[0], rows[3]])["medium"]["mean_B_minus_A"]["travel_time_s"] is None


@pytest.mark.parametrize("road,node,expected", [
    ("O3", (0, 0), (False, False)), ("E75", (1, 0), (True, False)),
    ("E76", (2, 2), (True, True)), ("E77", (3, 5), (False, True)),
    (":J105_0", (3, 1), (False, False)), ("D3", (4, 0), (False, False)),
])
def test_decision_domain_uses_frozen_topology(road, node, expected):
    from src.envs.j2_common import EGO_ROUTE, FROZEN_NET
    from src.envs.route_lane_plan import RouteLaneNetwork
    from src.j2_first_legal import FirstLegalEnv
    env = object.__new__(FirstLegalEnv)
    env.route_lane_plans = {"ego": RouteLaneNetwork(FROZEN_NET).plan(EGO_ROUTE, "passenger")}
    snapshot = frame((0., 0.)).observation
    env.observation_snapshot = lambda: snapshot
    env.control_state = lambda _: SimpleNamespace(active_step=0, lateral_decision_due=True, road=road)
    env._route_lane_position = lambda _: node
    assert env.decision_frame().bounds == lateral_bounds(*expected)


def test_original_reward_and_event_implementations_are_inherited():
    from src.j2_first_legal import FirstLegalEnv
    from src.j2_implicit_reward import J2ImplicitRewardEnv
    for method in ("step", "reward_summary", "reset", "has_pre_action_missed_exit"):
        assert getattr(FirstLegalEnv, method) is getattr(J2ImplicitRewardEnv, method)
