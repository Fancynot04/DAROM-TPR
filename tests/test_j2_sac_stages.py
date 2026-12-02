from copy import deepcopy

import pytest
import torch

from src.agents.j2_sac import J2SAC, J2SACConfig
from src.envs.j2_learning import J2Collector
from src.j2_bc import FORMAT, architecture
from src.j2_bc_expert import contract
from src.j2_sac_stages import actor_digest, frozen_audit, initialize_actor


def test_actor_only_initialization_preserves_sac_state_and_rng(tmp_path):
    reference, trainer = J2SAC("A"), J2SAC("A")
    state = dict(format=FORMAT, variant="A", architecture=architecture("A"), contract=contract(),
                 actor=reference.actor.state_dict())
    path = tmp_path / "actor.pt"
    torch.save(state, path)
    before_rng = torch.random.get_rng_state().clone()
    q_before = deepcopy(trainer.critic.state_dict())
    evidence = initialize_actor(trainer, path, state, "cpu")
    assert evidence["actor_state_sha256"] == actor_digest(reference.actor)
    assert torch.equal(torch.random.get_rng_state(), before_rng)
    for module in (trainer.critic, trainer.target_critic):
        assert all(torch.equal(value, module.state_dict()[key]) for key, value in q_before.items())
    assert not trainer.actor_optimizer.state and not trainer.critic_optimizer.state and not trainer.alpha_optimizer.state
    with pytest.raises(ValueError, match="Actor-only"):
        initialize_actor(trainer, path, {**state, "critic": trainer.critic.state_dict()}, "cpu")
    tampered = deepcopy(state)
    tampered["actor"]["encoder.observation_scale"][0] *= 2
    with pytest.raises(ValueError, match="normalization"):
        initialize_actor(trainer, path, tampered, "cpu")


def test_critic_warmup_freezes_policy_and_uses_one_step_gamma():
    trainer = J2SAC("A", J2SACConfig(gamma=.999))
    trainer.actor.requires_grad_(False)
    audit = frozen_audit(trainer)
    target_before = deepcopy(trainer.target_critic.state_dict())
    obs = torch.zeros(3, 139)
    live = torch.zeros(3, 98)
    mask = torch.tensor([False, True, True])
    batch = dict(actor_obs=obs, next_actor_obs=obs, critic_obs=live, next_critic_obs=live,
                 action=torch.zeros(3, 2), lateral_mask=mask, next_lateral_mask=mask,
                 bounds=torch.tensor([[-5., 5.], [0., 0.], [-5., 5.]]),
                 reward=torch.tensor([1., 2., -50.]), terminated=torch.tensor([False, False, True]),
                 truncated=torch.tensor([True, False, False]))
    batch["next_bounds"] = batch["bounds"]
    with torch.no_grad():
        seed = 29
        torch.manual_seed(seed)
        sample, active = trainer._policy_sample(obs[:2], mask[:2], batch["bounds"][:2])
        assert not active.any()
        assert not sample.action[:, 1].any() and not sample.log_prob_by_dim[:, 1].any()
        q1, q2 = trainer.target_critic(live[:2], sample.action, obs[:2])
        expected = batch["reward"].clone()
        expected[:2] += .999 * (torch.minimum(q1, q2) - trainer.log_alpha.exp() * sample.log_prob)
    torch.manual_seed(seed)
    torch.testing.assert_close(trainer.td_target(batch), expected)
    metrics = trainer.update_critic(batch)
    assert metrics["td_abs_max"] > 0 and frozen_audit(trainer) == audit
    assert any(not torch.equal(value, trainer.target_critic.state_dict()[key]) for key, value in target_before.items())
    assert all(parameter.grad is None for parameter in trainer.actor.parameters())
    trainer.actor.requires_grad_(True)
    assert trainer.update(batch)["lateral_batch_count"] == 1
    assert trainer.actor_optimizer.state and trainer.alpha_optimizer.state


def test_phase_boundary_releases_untruncated_transition_only_after_exit_check():
    class Environment:
        missed = True

        def has_pre_action_missed_exit(self):
            return self.missed

    collector = J2Collector(Environment())
    transition = object()
    collector.pending = transition
    with pytest.raises(RuntimeError, match="termination"):
        collector.commit_live_transition()
    assert collector.pending is transition
    collector.env.missed = False
    assert collector.commit_live_transition() == (transition,)
    assert collector.pending is None
