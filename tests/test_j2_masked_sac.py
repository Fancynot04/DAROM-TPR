from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from src.agents.j2_policy import J2Actor, J2TwinQ, PolicySample, effective_action
from src.agents.j2_replay import DecisionFrame, J2Replay, Transition
from src.agents.j2_sac import J2SAC, temperature_loss
from src.envs.j2_learning import J2Collector
from src.envs.j2_observation import J2ObservationSnapshot
from src.j2_checkpoint import evaluation_payload
from src.j2_training import load_policy, warmup_action


@pytest.fixture(scope="module", autouse=True)
def cpu_threads():
    prior = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(prior)


@pytest.mark.parametrize("variant", ("A", "B"))
def test_policy_forward_and_lateral_batch_selection(variant):
    actor = J2Actor(variant)
    head = actor.shared if variant == "A" else actor.lateral
    observed = []
    head.register_forward_hook(lambda _, args, result: observed.append((len(args[0]), result[0].shape[-1])))
    obs = torch.zeros(5, 139)
    mask = torch.tensor([False, True, False, True, False])
    features_seen = []
    actor.encoder.register_forward_hook(lambda _, __, output: features_seen.append(output))
    sample = actor(obs, mask)
    assert observed == ([(5, 2)] if variant == "A" else [(2, 1)])
    assert len(features_seen) == 1
    assert sample.action.shape == sample.log_prob_by_dim.shape == (5, 2)
    assert sample.raw_action.abs().max() <= 5
    assert torch.all(sample.action[~mask, 1] == 0) and torch.all(sample.log_prob_by_dim[~mask, 1] == 0)
    assert bool(torch.any(sample.raw_action[~mask, 1] != 0)) == (variant == "A")
    actor(obs, torch.zeros_like(mask))
    assert len(observed) == (2 if variant == "A" else 1)
    assert actor.parameter_counts()["actor_total"] == ({"A": 207172, "B": 208964}[variant])


def test_joint_critic_only_scales_traffic_and_action():
    critic = J2TwinQ()
    seen = []
    critic.q1.register_forward_pre_hook(lambda _, args: seen.append(args[0].clone()))
    state = torch.arange(98)[None].float().repeat(3, 1)
    action = torch.tensor([[5., -5.]]).repeat(3, 1)
    q1, q2 = critic(state, action)
    assert q1.shape == q2.shape == (3,) and seen[0].shape == (3, 100)
    torch.testing.assert_close(seen[0][:, :93], state[:, :93] / critic.traffic_scale)
    torch.testing.assert_close(seen[0][:, 93:98], state[:, 93:98])
    torch.testing.assert_close(seen[0][:, 98:], action / 5)


def test_tanh_log_density_uses_normalized_coordinates_per_dimension():
    actor = J2Actor("A")
    with torch.no_grad():
        actor.shared.mean.weight.zero_()
        actor.shared.mean.bias.copy_(torch.tensor([.3, -.7]))
        actor.shared.log_std.weight.zero_()
        actor.shared.log_std.bias.copy_(torch.tensor([-.2, .6]))
        sample = actor(torch.zeros(2, 139), torch.tensor([True, False]), deterministic=True)
        latent = actor.shared.mean.bias
        distribution = torch.distributions.Normal(latent, actor.shared.log_std.bias.exp())
        normalized = distribution.log_prob(latent) - torch.log(1.0 - latent.tanh().square())
    torch.testing.assert_close(sample.raw_action[0], 5 * latent.tanh())
    torch.testing.assert_close(sample.log_prob_by_dim[0], normalized)
    torch.testing.assert_close(sample.log_prob[1], normalized[0])


@pytest.mark.parametrize("variant", ("A", "B"))
def test_mixed_actor_gradient_matches_unbatched_objective(variant):
    torch.manual_seed(41)
    actor = J2Actor(variant)
    reference = deepcopy(actor)
    obs = torch.randn(5, 139)
    mask = torch.tensor([True, False, False, True, False])
    # Deterministic mean isolates mask/gradient behavior from random draws.
    sample = actor(obs, mask, deterministic=True)
    loss = (.01 * sample.log_prob - sample.action[:, 0] * sample.action[:, 1] - sample.action[:, 0]).mean()
    loss.backward()
    terms = []
    for i, due in enumerate(mask):
        encoded = reference.encoder(obs[i:i + 1])
        if variant == "A":
            act, lp = reference.shared(encoded, True)
            lon, lon_lp = act[0, 0], lp[0, 0]
            lat = act[0, 1] if due else 0
            lat_lp = lp[0, 1] if due else 0
        else:
            lon, lon_lp = (x.squeeze() for x in reference.longitudinal(encoded, True))
            lat, lat_lp = (x.squeeze() for x in reference.lateral(encoded, True)) if due else (0, 0)
        terms.append(.01 * (lon_lp + lat_lp) - lon * lat - lon)
    torch.stack(terms).mean().backward()
    assert all(x > 0 for x in actor.output_grad_norms())
    for actual, expected in zip(actor.parameters(), reference.parameters()):
        torch.testing.assert_close(actual.grad, expected.grad, atol=1e-6, rtol=1e-4)


def _batch(size=5):
    return {key: torch.zeros((size, *shape), dtype=torch.bool if key in J2Replay.FLAGS else torch.float32)
            for key, shape in J2Replay.SHAPES.items()}


@pytest.mark.parametrize("variant", ("A", "B"))
@pytest.mark.parametrize("mode", ("live", "actor_only", "live_actor"))
def test_no_due_lateral_gradient_even_after_adam_has_momentum(variant, mode):
    trainer = J2SAC(variant, critic_mode=mode)
    batch = _batch()
    batch["lateral_mask"][0] = True
    assert trainer.update(batch)["lat_output_grad_norm"] > 0
    if variant == "B":
        params = list(trainer.actor.lateral.parameters())
        prior_params = [p.detach().clone() for p in params]
        prior_state = deepcopy([trainer.actor_optimizer.state[p] for p in params])
        assert any(torch.count_nonzero(state["exp_avg"]) for state in prior_state)
    critic_before = [p.detach().clone() for p in trainer.critic.parameters()]
    batch["lateral_mask"].zero_()
    stats = trainer.update(batch)
    assert stats["lat_output_grad_norm"] == stats["lateral_batch_count"] == 0
    assert stats["lon_output_grad_norm"] > 0 and stats["encoder_grad_norm"] > 0
    assert all(np.isfinite(value) for value in stats.values() if value is not None)
    assert any(not torch.equal(a, b) for a, b in zip(critic_before, trainer.critic.parameters()))
    if variant == "B":
        for p, before, adam in zip(params, prior_params, prior_state):
            assert p.grad is None and torch.equal(p, before)
            for key, value in adam.items():
                assert torch.equal(value, trainer.actor_optimizer.state[p][key])


def test_next_mask_controls_target_and_only_true_termination_skips_bootstrap():
    class TargetPolicy(nn.Module):
        def forward(self, obs, mask):
            assert mask.tolist() == [True, False]
            actions = effective_action(torch.tensor([[1., 2.], [1., 3.]]), mask)
            return PolicySample(actions, actions, effective_action(torch.tensor([[-.5, -.7], [-.5, -.7]]), mask))

    class TargetQ(nn.Module):
        def forward(self, state, action, actor_obs):
            assert state[:, 0].tolist() == [7., 8.]
            return action.sum(1), action.sum(1) + 1

    trainer = J2SAC("A")
    trainer.actor = TargetPolicy()
    trainer.target_critic = TargetQ()
    batch = _batch(3)
    batch["reward"][:] = torch.tensor([1., 2., 3.])
    batch["lateral_mask"][:] = torch.tensor([False, True, False])
    batch["next_lateral_mask"][:] = torch.tensor([True, False, True])
    batch["next_critic_obs"][:, 0] = torch.tensor([7., 8., 9.])
    batch["truncated"][1] = True
    batch["terminated"][2] = True
    expected = torch.tensor([1 + .99 * (3 + .01 * 1.2), 2 + .99 * (1 + .01 * .5), 3.])
    actual = trainer.td_target(batch)
    torch.testing.assert_close(actual, expected)
    assert not actual.requires_grad


def test_current_mask_used_for_replay_q_and_dynamical_temperature():
    trainer = J2SAC("A")
    recorded = []
    trainer.critic.register_forward_pre_hook(lambda _, args: recorded.append(args[1].detach().clone()))
    batch = _batch(2)
    batch["action"][:] = torch.tensor([[2., 3.], [4., -2.]])
    batch["lateral_mask"][1] = True
    batch["next_lateral_mask"][0] = True
    trainer.update(batch)
    torch.testing.assert_close(recorded[0], torch.tensor([[2., 0.], [4., -2.]]))
    assert recorded[1][0, 1] == 0
    log_alpha = torch.tensor(-2., requires_grad=True)
    log_prob = torch.tensor([-.5, -.7], requires_grad=True)
    loss = temperature_loss(log_alpha, log_prob, batch["lateral_mask"])
    loss.backward()
    assert log_prob.grad is None
    torch.testing.assert_close(log_alpha.grad, torch.tensor(2.1))


def frame(step):
    actor = np.zeros(139, dtype=np.float32)
    critic = np.zeros(98, dtype=np.float32)
    actor[-1] = critic[-1] = step % 5 / 5
    return DecisionFrame(J2ObservationSnapshot(step, 100 + step * .1, 0, actor, critic), step % 5 == 0)


def test_uniform_replay_rollover_and_episode_boundary():
    replay = J2Replay(2, 42)
    replay.add(Transition(frame(0), np.array([2, 3]), 1, frame(1)))
    replay.add(Transition(frame(4), np.array([5, 0]), 2, frame(5), truncated=True))
    assert replay.data["next_lateral_mask"].tolist() == [False, True]
    assert replay.lateral_count == 1
    replay.add(Transition(frame(1), np.array([0, 0]), 2, None, terminated=True))
    assert replay.lateral_count == 0 and torch.all(~replay.sample(2, "cpu")["lateral_mask"])
    with pytest.raises(ValueError, match="same episode"):
        replay.add(Transition(frame(5), np.array([0, 0]), 2, frame(0)))
    with pytest.raises(ValueError, match="omit the next observation"):
        replay.add(Transition(frame(5), np.array([0, 0]), 2, None, truncated=True))
    with pytest.raises(ValueError, match="off-cycle"):
        replay.add(Transition(frame(2), np.array([0, -3]), 2, frame(3)))
    rng = np.random.default_rng(42)
    assert warmup_action(rng, frame(2))[1] == 0 and warmup_action(rng, frame(5))[1] != 0


@pytest.mark.parametrize("reason", ("Missed Exit", "Timeout", "Collision", "Arrived", "Emergency Braking"))
def test_collector_preserves_terminal_reward_and_real_final_state(reason):
    env = SimpleNamespace(current=frame(4))
    env.observation_snapshot = lambda: env.current.observation
    env.decision_frame = lambda: env.current
    env.reset = lambda: None

    def step(_actions):
        current = env.current
        successor = frame(current.observation.active_step + 1)
        done = current.observation.active_step == 5
        pre = done and reason == "Missed Exit"
        info = dict(pre_step_terminal=pre, terminal_reason=reason if done else None,
                    simulation_time=successor.observation.simulation_time,
                    lateral_control_intent=None if pre else dict(active_step=current.observation.active_step,
                                                                 lateral_decision_due=current.lateral_mask))
        env.current = successor
        # Even if an outer time limit also fires, the task event takes precedence.
        return None, {"ego": -5 if done else 2}, {"ego": done}, {"ego": done}, {"ego": info}

    env.step = step
    collector = J2Collector(env)
    assert not collector.step(env.current, [1., 4.]).transitions
    with pytest.raises(RuntimeError, match="prior episode"):
        collector.reset()
    result = collector.step(env.current, [3., -4.])
    replay = J2Replay(2, 11)
    for transition in result.transitions:
        replay.add(transition)
    if reason == "Missed Exit":
        assert not result.advanced and len(replay) == 1
        assert replay.data["reward"][0] == -3 and replay.data["terminated"][0]
        assert replay.data["action"][0].tolist() == [1., 0.]
    else:
        assert result.advanced and len(replay) == 2
        assert replay.data["action"][1].tolist() == [3., -4.]
        assert not replay.data["truncated"][1] and replay.data["terminated"][1]
        assert result.transitions[-1].next_frame is None
    collector.reset()


def test_checkpoint_requires_variant_and_observation_layout(tmp_path):
    trainer = J2SAC("B")
    payload = evaluation_payload(trainer, {"steps": 3}, {}, 42)
    path = tmp_path / "checkpoint.pt"
    torch.save(payload, path)
    actor, progress = load_policy(path, "cpu", "B")
    assert actor.variant == "B" and progress["steps"] == 3
    assert payload["kind"] == "evaluation" and "optimizers" not in payload
    with pytest.raises(ValueError, match="Incompatible"):
        load_policy(path, "cpu", "A")
    payload["observation"]["actor"][0][0] = "same_dim_different_semantics"
    torch.save(payload, path)
    with pytest.raises(ValueError, match="Incompatible"):
        load_policy(path, "cpu")


@pytest.mark.parametrize("mode,width", [("live", 100), ("actor_only", 141), ("live_actor", 231)])
def test_critic_fields_at_each_sac_call(mode, width):
    trainer = J2SAC("A", critic_mode=mode)
    batch = _batch(3)
    for prefix, offset in [("", 10), ("next_", 1000)]:
        batch[prefix + "actor_obs"][:] = torch.arange(417).reshape(3, 139) + offset
        batch[prefix + "critic_obs"][:] = torch.arange(294).reshape(3, 98) - offset
    batch["action"][:] = torch.tensor([1., 3.])
    batch["lateral_mask"][1] = True
    batch["next_lateral_mask"][0] = True
    batch["terminated"][1] = True
    batch["truncated"][2] = True

    def expected(prefix):
        live = batch[prefix + "critic_obs"].clone()
        actor = batch[prefix + "actor_obs"].clone()
        scale = torch.tensor([1000., 5., 30.] + [50., 20., 30.] * 30)
        live[:, :93] /= scale
        actor[:, :93] /= scale
        actor[:, 93:133] /= 5
        actor[:, 133] /= 20
        return {"live": live, "actor_only": actor, "live_actor": torch.cat([live, actor[:, 3:134]], 1)}[mode]

    online, targets = [], []
    for critic, seen in [(trainer.critic, online), (trainer.target_critic, targets)]:
        for q in (critic.q1, critic.q2):
            q.register_forward_pre_hook(lambda _, args, dst=seen: dst.append(args[0].detach().clone()))
    trainer.update(batch)
    assert len(online) == 4 and len(targets) == 2
    for x in online:
        assert x.shape == (3, width)
        torch.testing.assert_close(x[:, :-2], expected(""))
        assert (x[[0, 2], -1] == 0).all()
    torch.testing.assert_close(online[0][:, -2:], effective_action(batch["action"], batch["lateral_mask"]) / 5)
    for x in targets:
        torch.testing.assert_close(x[:, :-2], expected("next_")[[0, 2]])
        assert x[1, -1] == 0


@pytest.mark.parametrize("variant", ("A", "B"))
@pytest.mark.parametrize("mode", ("live", "actor_only", "live_actor"))
def test_actor_checkpoint_inference_without_critic(tmp_path, variant, mode):
    trainer = J2SAC(variant, critic_mode=mode)
    payload = evaluation_payload(trainer, {"steps": 3}, {}, 42)
    assert payload["critic_mode"] == mode
    if mode == "live":
        del payload["critic_mode"]  # Historical v2 evaluation format.
    path = tmp_path / "policy.pt"
    torch.save(payload, path)
    actor, _ = load_policy(path, "cpu", variant)
    obs, mask = torch.randn(3, 139), torch.tensor([True, False, True])
    with torch.no_grad():
        assert torch.equal(actor(obs, mask, deterministic=True).action,
                           trainer.actor(obs, mask, deterministic=True).action)
