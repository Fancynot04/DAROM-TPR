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


def test_keep_probability_absorbs_forbidden_left_tail():
    actor = J2Actor("A")
    obs = torch.zeros(1,139)
    with torch.no_grad():
        actor.shared.mean.weight.zero_()
        actor.shared.mean.bias[1] = 2.
        actor.shared.log_std.weight.zero_()
        actor.shared.log_std.bias.fill_(-1.)
        _, mapped, mapped_cls = outputs(actor, obs, torch.tensor([[-5.,KEEP_EDGE]]))
        _, raw, raw_cls = outputs(actor, obs, torch.tensor([[-5.,5.]]))
    torch.testing.assert_close(mapped[:,1], raw[:,1]+raw[:,2])
    assert mapped_cls.item()==1 and raw_cls.item()==2 and raw[0,2]>.99


def test_brake_weight_targets_only_valid_critical_requests():
    from src.j2_bc import braking_metrics

    prediction = torch.tensor([.2, -.2, .5])
    targets = torch.tensor([-.6, -.1, -.9])
    valid = torch.tensor([True, True, False])
    metrics = braking_metrics(prediction, targets, valid)
    assert metrics["critical"]["n"] == 1 and metrics["critical"]["positive_rate"] == 1.
    assert metrics["critical"]["mae_mps2"] == pytest.approx(4.)
    assert metrics["normal"]["mae_mps2"] == pytest.approx(.5)
    assert metrics["decel"]["positive_rate"] == .5

    actor = J2Actor("A")
    obs = torch.zeros(3, 139)
    bounds = torch.tensor([[-5., 5.]] * 3)
    data = (obs, targets, bounds, torch.ones(3, dtype=torch.long), valid, torch.zeros_like(valid))
    ordinary, lon, _ = objective(actor, data, 1., 1.)
    weighted, _, _ = objective(actor, data, 1., 1., brake_weight=4.)
    expected_increase = 3. * torch.nn.functional.smooth_l1_loss(lon[0], targets[0]) / valid.sum()
    torch.testing.assert_close(weighted - ordinary, expected_increase.double())


def test_native_interval_labels_and_invalid_steps():
    from src.j2_native_labels import labels

    trace = [
        {"time": step/10, "ego": {"road": "E75", "lane": 0, "settled": True,
                                  "speed_mps": 20.-step/5, "acceleration_mps2": -2.},
         "lanes": {"left": {"legal_lateral_neighbor": True}, "right": {"legal_lateral_neighbor": False}},
         "native_lc_state": {"1": [9,9], "-1": [1<<30,1<<30]}}
        for step in range(11)
    ]
    trace[2]["native_lc_state"]["1"] = [2,2]
    event = {"start_time": .2, "status": "completed", "source": 0, "target": 1}
    inferred = labels(trace, [event])
    assert inferred[0]["direction"] == 1 and inferred[0]["request"] == pytest.approx(-2.2)
    assert all(r["direction"] is None for r in inferred[1:5])
    assert inferred[5]["direction"] == 0
    trace[1]["ego"]["road"] = ":connector"
    trace[7]["ego"]["settled"] = False
    inferred = labels(trace, [event])
    assert inferred[0]["direction"] is None and inferred[5]["direction"] is None


def test_native_emergency_deceleration_exceeding_actuator_is_invalid():
    from src.j2_native_labels import labels

    trace = [{"time": t, "ego": {"road": "E75", "speed_mps": speed, "acceleration_mps2": -9.}}
             for t,speed in ((0.,10.),(.1,9.1))]
    sample, = labels(trace, [])
    assert sample["actual"] == pytest.approx(-9.) and not sample["lon_valid"]


def test_event_sampler_preserves_keep_and_ignores_nondecisions():
    from src.j2_bc_events import decision_groups, sampling_weights

    obs = [0.] * 139
    records = []
    for i in range(31):
        due = i % 5 == 0
        label = (1 if i in (20, 25) else 0) if due else None
        intent = dict(request_id="r1" if label else None,
                      disposition="submitted" if i == 20 else "deduplicated" if i == 25 else "zero_intent")
        records.append(dict(seed=7, obs_actor=obs.copy(), bounds=[0., 5.], lateral_mask=due, lat_valid=due,
                            lateral_class=label, feedback=dict(intent=intent, trace=dict(road="E75"))))
    records[30]["obs_actor"][-2] = 1.
    groups = decision_groups(records)
    assert groups[0] == groups[15] == ("preparation", (7, "r1"))
    assert records[15]["lateral_class"] == 0
    assert groups[20] == groups[25] == ("left", (7, "r1"))
    assert groups[30][0] == "in_flight"
    weights = sampling_weights(groups)
    assert weights[1] == 0 and weights[20] + weights[25] == pytest.approx(.07)
    records[25]["feedback"]["intent"]["request_id"] = None
    assert decision_groups(records)[25] is None


def test_independent_imitation_masks_share_no_sampling_indices():
    from src.j2_bc import independent_objective, loss_inputs

    torch.manual_seed(22)
    actor = J2Actor("B")
    batch = (torch.randn(4,139), torch.tensor([-.5, 0., .2, .7]), torch.zeros(4,2),
             torch.tensor([1,1,0,2]), torch.ones(4,dtype=torch.bool), torch.ones(4,dtype=torch.bool))
    lateral = [t[[2,3]] for t in batch]
    lon_only = (*batch[:-1], torch.zeros(4,dtype=torch.bool))
    lat_only = (*lateral[:4], torch.zeros(2,dtype=torch.bool), lateral[-1])
    expected = (objective(actor, loss_inputs(lon_only,"raw"), 1., 1., 4.)[0] +
                objective(actor, loss_inputs(lat_only,"raw"), 1., 1., 4.)[0])
    loss = independent_objective(actor,batch,lateral,1.,1.,4.)
    torch.testing.assert_close(loss,expected)
