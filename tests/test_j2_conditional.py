"""The conditional path must agree for rollout, replay and counterfactual inputs."""

import numpy as np
import pytest
import torch

from src.agents.j2_policy import J2Actor, lateral_condition
from src.agents.j2_sac import J2SAC
from src.envs.j2_observation import J2ObservationSnapshot
from src.j2_first_legal import LegalFrame, lateral_bounds
from src.j2_training import policy_action


@pytest.mark.parametrize("variant", ["C-full", "C-context"])
def test_zero_init_and_rollout_reconstruction(variant):
    torch.manual_seed(42)
    baseline = J2SAC("B")
    torch.manual_seed(42)
    trainer = J2SAC(variant)
    assert trainer.actor.parameter_counts()["actor_total"] == 210084
    for x, y in zip(baseline.critic.parameters(), trainer.critic.parameters()):
        assert torch.equal(x, y)
    for step, domain in [(0, lateral_bounds(True, False)), (1, (-5., 5.)), (0, (0., 0.))]:
        obs = np.zeros(139, dtype=np.float32)
        obs[-5:] = [.3, -.2, -1, 1, step / 5]
        frame = LegalFrame(J2ObservationSnapshot(step, step / 10, 0, obs, np.zeros(98)), step == 0, domain)
        base = policy_action(baseline.actor, frame, "cpu", deterministic=True)
        actual = policy_action(trainer.actor, frame, "cpu", deterministic=True)
        np.testing.assert_allclose(actual, base, atol=1e-6)
        observation = torch.from_numpy(obs[None])
        mask = torch.tensor([frame.lateral_mask])
        bounds = torch.tensor([domain])
        active = mask & (bounds[:, 1] > bounds[:, 0])
        context = lateral_condition(observation, active, torch.from_numpy(actual[1:]), variant)
        np.testing.assert_allclose(context.detach()[0], [*frame.mapping_log["context"],
                                   frame.mapping_log["active"], frame.mapping_log["current_channel"]])
        # Stochastic rollout and SAC consume the same proposal in the same order.
        torch.manual_seed(9)
        action = policy_action(trainer.actor, frame, "cpu", deterministic=False)
        torch.manual_seed(9)
        sample, _ = trainer._policy_sample(observation, mask, bounds)
        np.testing.assert_array_equal(action, sample.action.detach()[0])
        assert sample.log_prob_by_dim[0, 1].item() == 0 if not active.item() else torch.isfinite(sample.log_prob).all()


@pytest.mark.parametrize("variant", ["C-full", "C-context"])
def test_direct_indirect_and_density_gradients(variant):
    torch.manual_seed(271)
    trainer = J2SAC(variant)
    actor = trainer.actor
    observations = torch.randn(12, 139)
    active = torch.ones(12, dtype=torch.bool)
    bounds = torch.tensor([lateral_bounds(True, False)] * 12)
    with torch.no_grad():
        actor.longitudinal.mlp[0].weight[:, -1].fill_(.25)
    sample, _ = trainer._policy_sample(observations, active, bounds)
    lon, lat = sample.action.unbind(1)
    lateral_parameters = tuple(actor.lateral.parameters())

    def norm(loss, parameters):
        gradients = torch.autograd.grad(loss, parameters, allow_unused=True, retain_graph=True)
        return sum(x.abs().sum().item() for x in gradients if x is not None)

    def q_value(x, y):
        q1, q2 = trainer.critic(torch.zeros(12, 98), torch.stack((x, y), 1))
        return torch.minimum(q1, q2).sum()

    assert norm(q_value(lon.detach(), lat), lateral_parameters) > 0
    assert (norm(q_value(lon, lat.detach()), lateral_parameters) > 0) == (variant == "C-full")
    assert (norm(sample.log_prob_by_dim[:, 0].sum(), lateral_parameters) > 0) == (variant == "C-full")
    assert norm(q_value(lon, lat), tuple(actor.encoder.parameters())) > 0
    with torch.no_grad():
        # Both inputs are inside the executor's keep-intent bin.
        args = observations, active, bounds
        a = actor.conditional_sample(*args, deterministic=True, forced_mapped=torch.full((12,), -.5))
        b = actor.conditional_sample(*args, deterministic=True, forced_mapped=torch.full((12,), .5))
        assert torch.equal(a[:, 0], b[:, 0]) == (variant == "C-context")


def test_offline_audit_preserves_mask_and_current_channel():
    from src.j2_checkpoint import evaluation_payload
    from src.j2_condition_audit import audit
    from src.j2_first_legal import ACTION_VERSION

    trainer = J2SAC("C-context")
    state = evaluation_payload(trainer, {"steps": 3}, {"action_version": ACTION_VERSION}, 42)
    state.update(critic=trainer.critic.state_dict(), replay={"size": 3, "data": {
        "actor_obs": torch.zeros(3, 139), "critic_obs": torch.zeros(3, 98),
        "lateral_mask": torch.tensor([True, False, True]), "bounds": torch.tensor([[-5., 5.], [-5., 5.], [0., 0.]])}})
    rows = sorted(audit(state, 3, 42), key=lambda row: row["slot"])
    assert rows[0]["p_left"] > 0 and rows[0]["p_right"] > 0
    for row in rows:
        assert row["d_min_q_d_mapped_via_lon"] == row["d_lon_logp_d_mapped"] == row["current_channel"] == 0
        assert sum(row[k] for k in ("p_left", "p_keep", "p_right")) == pytest.approx(1)
    assert all(row["p_keep"] == 1 and not row["lon_latent_at_fixed_mapped"] for row in rows[1:])
