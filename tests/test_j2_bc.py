import torch
import pytest

from src.agents.j2_policy import J2Actor
from src.j2_bc import FORMAT, architecture, contract, load_actor, objective, outputs
from src.j2_first_legal import KEEP_EDGE


@pytest.mark.parametrize("variant", ["A", "B"])
def test_actor_only_roundtrip_and_masked_supervision(tmp_path, variant):
    torch.manual_seed(42)
    actor = J2Actor(variant)
    obs = torch.randn(4, 139)
    due = torch.tensor([True, True, False, False])
    bounds = torch.tensor([[-5., 5.], [-KEEP_EDGE, 5.], [-5., KEEP_EDGE], [0., 0.]])
    lon, probabilities, _ = outputs(actor, obs, bounds)
    direct = actor(obs, due, deterministic=True)
    torch.testing.assert_close(lon * 5, direct.action[:, 0])
    torch.testing.assert_close(probabilities.sum(1), torch.ones(4, dtype=torch.double))
    assert probabilities[1, 0] == probabilities[2, 2] == 0 and probabilities[3, 1] == 1
    # All nondecision labels ignored. Only the longitudinal Huber term contributes.
    off = torch.zeros_like(due)
    loss, _, _ = objective(actor, (obs, lon.detach(), bounds, torch.zeros(4, dtype=torch.long), due, off), 5., 1.)
    loss.backward()
    assert loss == 0 and all(p.grad is None or torch.isfinite(p.grad).all() for p in actor.parameters())
    path = tmp_path / "actor.pt"
    torch.save(dict(format=FORMAT, architecture=architecture(variant), variant=variant, contract=contract(), actor=actor.state_dict()), path)
    restored, _ = load_actor(path)
    actual = restored(obs, due, deterministic=True)
    torch.testing.assert_close(actual.action, direct.action, atol=0, rtol=0)
    for model in (actor, restored):
        torch.manual_seed(123)
        sampled = model(obs, due).action
        if model is actor:
            expected = sampled
        else:
            torch.testing.assert_close(sampled, expected, atol=0, rtol=0)
