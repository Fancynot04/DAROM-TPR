"""Verify C-Hybrid execution, exact SAC sums and persistent action semantics."""

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src.agents.j2_policy import HYBRID_VARIANT, J2Actor
from src.agents.j2_replay import Transition
from src.agents.j2_sac import J2SAC, J2SACConfig, hybrid_actor_losses
from src.envs.control import parse_action
from src.envs.j2_observation import J2ObservationSnapshot
from src.experiment_tracking import sha256
from src.j2_c_rewards import PARAMETERS, PREDICTED_OPPORTUNITY
from src.j2_checkpoint import (
    episode_traffic, evaluation_payload, restore_training, source_hashes, training_state, validate_resume, validate_weights,
)
from src.j2_critic_compat import PRE_HYBRID_ENTRY_HASHES, PRE_NATIVE_ENTRY_HASHES
from src.j2_first_legal import LegalReplay, lateral_bounds
from src.j2_hybrid import HybridEnv, HybridFrame, HybridReplay
from src.j2_training import EpisodeLog, _resolve_reward, policy_action, warmup_action


@pytest.fixture(autouse=True, scope="module")
def one_torch_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def frame(step, bounds, **events):
    actor, critic = np.zeros(139, dtype=np.float32), np.zeros(98, dtype=np.float32)
    actor[-1] = critic[-1] = step % 5 / 5
    return HybridFrame(J2ObservationSnapshot(step, step * .1, 0, actor, critic), step % 5 == 0, bounds,
                       event_flags=events)


def states():
    obs = torch.zeros(4, 139)
    due = torch.tensor([True, True, True, False])
    bounds = torch.tensor([(-5., 5.), lateral_bounds(True, False), (0., 0.), (-5., 5.)])
    return obs, due, bounds


def batch():
    obs, due, bounds = states()
    critic = torch.zeros(4, 98)
    return dict(actor_obs=obs, critic_obs=critic, lateral_mask=due, bounds=bounds,
                action=torch.tensor([[.1, -5.], [.2, 5.], [.3, 0.], [.4, 0.]]),
                reward=torch.arange(4, dtype=torch.float32), next_actor_obs=obs, next_critic_obs=critic,
                next_lateral_mask=due, next_bounds=bounds, terminated=torch.tensor([False, False, True, False]),
                truncated=torch.tensor([False, False, False, True]))


def test_categorical_mask_and_executor_codes():
    torch.manual_seed(42)
    continuous = J2SAC("C-full")
    torch.manual_seed(42)
    hybrid = J2SAC(HYBRID_VARIANT)
    for target, baseline in zip(hybrid.critic.parameters(), continuous.critic.parameters(), strict=True):
        assert torch.equal(target, baseline)
    actor = hybrid.actor
    actor.lateral.logits.weight.data.zero_()
    actor.lateral.logits.bias.data.copy_(torch.tensor([1., .5, 20.]))
    obs, due, bounds = states()
    sample = actor(obs, due, bounds=bounds, deterministic=True)
    assert sample.action[:, 1].tolist() == [-5., 5., 0., 0.]
    assert sample.lateral_probabilities[1, 2] == 0
    assert sample.lateral_probabilities[2:].tolist() == [[0., 1., 0.], [0., 1., 0.]]
    assert sample.log_prob_by_dim[2:, 1].tolist() == [0., 0.]
    due_frame = frame(5, lateral_bounds(True, False))
    assert parse_action(policy_action(actor, due_frame, "cpu", deterministic=True))[1] == 1
    with pytest.raises(ValueError, match="categorical"):
        policy_action(actor, due_frame, "cpu", deterministic=True, forced_mapped=-5.)
    with pytest.raises(ValueError, match="categorical"):
        policy_action(actor, due_frame, "cpu", deterministic=True, forced_mapped=1.)
    rng = np.random.default_rng(42)
    assert {parse_action(warmup_action(rng, due_frame))[1] for _ in range(50)} == {0, 1}
    assert warmup_action(rng, frame(1, (-5., 5.)))[1] == 0.


def test_lon_conditions_on_intent_and_keeps_context_off_cycle():
    actor = J2Actor(HYBRID_VARIANT)
    with torch.no_grad():
        for layer in (actor.longitudinal.mlp[0], actor.longitudinal.mlp[2], actor.longitudinal.mean):
            layer.weight.zero_()
            layer.bias.zero_()
        actor.longitudinal.mlp[0].weight[0, -1] = .2
        actor.longitudinal.mlp[0].weight[0, -7] = 1.
        actor.longitudinal.mlp[2].weight[0, 0] = 1.
        actor.longitudinal.mean.weight[0, 0] = 1.
    obs, due, bounds = states()
    obs[:, -5] = .5
    forced = actor.conditional_sample(obs, due, bounds, deterministic=True,
                                      forced_mapped=torch.tensor([5., 5., 0., 0.]))
    keep = actor.conditional_sample(obs, due, bounds, deterministic=True, forced_mapped=torch.zeros(4))
    torch.testing.assert_close(keep[:, 0], (5. * torch.tensor(.5).tanh()).expand(4))
    assert torch.all(forced[:2, 0] > keep[:2, 0])
    torch.testing.assert_close(forced[2:, 0], keep[2:, 0])


def test_exact_branch_objectives_and_gradient_paths():
    actor = J2Actor(HYBRID_VARIANT)
    branches = actor.hybrid_branches(*states())
    assert list(zip(branches.rows.tolist(), branches.categories.tolist())) == [
        (0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (2, 1), (3, 1),
    ]
    assert branches.legal_count.tolist() == [3, 2, 1, 1]
    q = branches.action[:, 0] * .1 + branches.action[:, 1]
    lon_loss, lat_loss = hybrid_actor_losses(branches, q, .4, .3)
    p, logp = branches.probability, branches.lat_log_prob
    cost = .4 * branches.lon_log_prob - q
    torch.testing.assert_close(lon_loss, (p * cost).sum() / 4.)
    torch.testing.assert_close(lat_loss, (p[:5] * (cost[:5] + .3 * logp[:5])).sum() / 2.)
    lon_params = (actor.longitudinal.mean.weight,)
    lat_params = (actor.lateral.logits.bias,)
    encoder_params = tuple(actor.encoder.parameters())
    for loss, present, absent in ((lon_loss, lon_params, lat_params), (lat_loss, lat_params, lon_params)):
        own, other, *encoder = torch.autograd.grad(loss, (*present, *absent, *encoder_params),
                                                  allow_unused=True, retain_graph=True)
        assert own.abs().sum() > 0 and other is None
        assert sum(weight.abs().sum() for weight in encoder if weight is not None) > 0


def test_target_hand_sum_with_termination_truncation_and_independent_entropies():
    trainer = J2SAC(HYBRID_VARIANT)
    data = batch()
    with torch.no_grad():
        trainer.log_alpha.fill_(-1.1)
        trainer.log_lat_alpha.fill_(-.7)
        bootstrap = ~data["terminated"]
        torch.manual_seed(13)
        branches = trainer.actor.hybrid_branches(data["next_actor_obs"][bootstrap], data["next_lateral_mask"][bootstrap],
                                                 data["next_bounds"][bootstrap])
        q1, q2 = trainer.target_critic(data["next_critic_obs"][bootstrap][branches.rows], branches.action)
        output = data["reward"].clone()
        for row, index in enumerate(bootstrap.nonzero()[:, 0]):
            take = branches.rows == row
            min_q = torch.minimum(q1[take], q2[take])
            value = min_q - trainer.log_alpha.exp() * branches.lon_log_prob[take]
            value -= trainer.log_lat_alpha.exp() * branches.lat_log_prob[take]
            output[index] += trainer.config.gamma * (branches.probability[take] * value).sum()
        torch.manual_seed(13)
        torch.testing.assert_close(trainer.td_target(data), output)
    assert output[2] == data["reward"][2]
    assert output[3] != data["reward"][3]


def test_temperature_direction_and_skip_with_adam_state():
    trainer = J2SAC(HYBRID_VARIANT)
    data = batch()
    logits = trainer.actor.lateral.logits
    with torch.no_grad():
        logits.weight.zero_()
        logits.bias.zero_()
    first = trainer.update(data)
    assert first["lateral_batch_count"] == 2
    assert first["lat_target_entropy"] == pytest.approx(.7 * (np.log(3.) + np.log(2.)) / 2)
    assert first["lat_entropy"] > first["lat_target_entropy"] and first["lat_alpha"] < .01
    trainer.lat_alpha_optimizer.state.clear()
    logits.bias.data.copy_(torch.tensor([30., 0., -30.]))
    second = trainer.update(data)
    assert second["lat_entropy"] < second["lat_target_entropy"] and second["lat_alpha"] > first["lat_alpha"]
    before = trainer.log_lat_alpha.detach().clone()
    before_optimizer_step = trainer.lat_alpha_optimizer.state[trainer.log_lat_alpha]["step"].item()
    data["bounds"].zero_()
    data["next_bounds"].zero_()
    data["action"][:, 1] = 0.
    third = trainer.update(data)
    assert third["lateral_batch_count"] == 0
    assert third["lat_actor_loss"] is third["lat_entropy"] is third["lat_alpha_loss"] is None
    assert third["lat_output_grad_norm"] == 0.
    assert torch.equal(trainer.log_lat_alpha, before)
    assert trainer.lat_alpha_optimizer.state[trainer.log_lat_alpha]["step"] == before_optimizer_step


def test_replay_ring_and_checkpoint_round_trip():
    replay = HybridReplay(2, seed=42)
    both = (-5., 5.)
    f0 = frame(0, both, requested=True, submitted=True)
    f1 = frame(1, both, physical_completed=True)
    f5 = frame(5, lateral_bounds(True, False))
    replay.add(Transition(f0, np.array([.1, 5.]), .1, f1))
    replay.add(Transition(f1, np.array([.2, 0.]), .2, None, terminated=True))
    replay.add(Transition(f5, np.array([.3, 0.]), .3, frame(6, both), truncated=True))
    expected_counts = replay.distribution()
    assert expected_counts["left"]["transitions"] == 0
    assert expected_counts["off_cycle"]["physical_completed"] == 1
    with pytest.raises(ValueError, match="categorical"):
        replay.add(Transition(f5, np.array([.3, -5.]), .3, None, terminated=True))
    with pytest.raises(ValueError, match="categorical"):
        replay.add(Transition(f5, np.array([.3, 1.]), .3, None, terminated=True))
    assert replay.distribution() == expected_counts
    cfg = J2SACConfig(batch_size=2, replay_capacity=2)
    trainer = J2SAC(HYBRID_VARIANT, cfg)
    trainer.update(batch())
    state = deepcopy(training_state(trainer, {"steps": 3}, {"train_seed": 42}, {}, np.random.default_rng(42), "cpu"))
    state["replay"] = replay.state_dict()
    loaded = HybridReplay(2, seed=17)
    restored = J2SAC(HYBRID_VARIANT, cfg)
    restore_training(state, restored, loaded)
    assert loaded.distribution() == expected_counts
    assert torch.equal(restored.log_alpha, trainer.log_alpha)
    assert torch.equal(restored.log_lat_alpha, trainer.log_lat_alpha)
    assert restored.lat_alpha_optimizer.state[restored.log_lat_alpha]["step"] == 1
    sampled, indices = replay.sample(2, "cpu", return_indices=True)
    reloaded, restored_indices = loaded.sample(2, "cpu", return_indices=True)
    np.testing.assert_array_equal(indices, restored_indices)
    assert all(torch.equal(value, reloaded[key]) for key, value in sampled.items())
    torch.manual_seed(916)
    original_metrics = trainer.update(batch())
    torch.manual_seed(916)
    assert restored.update(batch()) == original_metrics
    for parameter, resumed in zip(trainer.actor.parameters(), restored.actor.parameters(), strict=True):
        torch.testing.assert_close(parameter, resumed, rtol=0., atol=0.)
    with pytest.raises(ValueError, match="versioned Replay"):
        loaded.load_state_dict(LegalReplay(2, seed=42).state_dict())
    old = evaluation_payload(J2SAC("C-full", cfg), {}, {}, 42)
    assert validate_weights(old) == "C-full"
    with pytest.raises(ValueError, match="variant"):
        validate_weights(old, HYBRID_VARIANT)
    assert validate_weights(state) == HYBRID_VARIANT


def test_frozen_reward_and_observation_selection():
    args = SimpleNamespace(variant=HYBRID_VARIANT)
    _resolve_reward(args)
    assert args.legal_actions and args.hybrid and args.reward_version == PREDICTED_OPPORTUNITY
    params = PARAMETERS[args.reward_version]
    assert params["obstruction_prediction"]["horizon_s"] == 5.
    assert params["speed_reference_mps"] == 30. and params["missed_window_cost"] == 1.
    assert params["following_multiplier"] == 2. and params["lane_change_weight"] == 1.
    assert HybridEnv.OBS_FORWARD_RADIUS_M == 120. and HybridEnv.OBS_RADIUS_M == 50.
    assert HybridEnv.PRIORITIZE_OWN_LANE_LEADER and HybridEnv.OBS_SHAPE == (31, 3)


def test_candidate_probability_and_physical_owner_link():
    log = EpisodeLog()
    due = frame(0, (-5., 5.))
    due.mapping_log.update(probability_source="policy", probabilities=dict(left=.55, keep=.35, right=.1))
    candidates = [("E76", 0, 1, "leader")]
    for direction, request in ((-1, "wrong-side"), (1, "matching")):
        log._record_opportunities(SimpleNamespace(info={
            "opportunity_candidates": candidates, "lateral_control_events": [],
            "lateral_control_intent": {"actor_direction": direction, "request_id": request},
        }), due)
    log._record_opportunities(SimpleNamespace(info={"lateral_control_events": [
        {"request_id": "wrong-side", "event": "completed"}, {"request_id": "matching", "event": "completed"},
    ]}), frame(1, (-5., 5.)))
    assert log._opportunity_summary() == dict(matching_intent_frames=1, matching_submissions=1,
                                             linked_physical_completions=1,
                                             policy={"candidate_frames": 2, "mean_matching_probability": .55},
                                             warmup={"candidate_frames": 0, "mean_matching_probability": None})

    data = batch()
    data["candidate_left"] = torch.tensor([False, True, False, False])
    data["candidate_right"] = torch.tensor([False, True, False, False])
    metrics = J2SAC(HYBRID_VARIANT).update(data)
    candidate = metrics["opportunity_action_q"]
    assert candidate["batch_row"] == 1
    assert candidate["candidate_directions"] == ["left"]
    assert set(candidate["directions"]) == {"left", "keep"}


def test_frozen_continuous_checkpoint_source_compatibility():
    cfg = J2SACConfig(batch_size=2, replay_capacity=2)
    runtime = dict(reward_version=PREDICTED_OPPORTUNITY, reward_parameters=PARAMETERS[PREDICTED_OPPORTUNITY],
                   action_version="j2_zero_centered_legal_v1")
    progress = dict(steps=1, episodes=1, warmup_steps=1, replay_size=1, next_resume_step=2, next_eval_checkpoint_step=2)
    state = evaluation_payload(J2SAC("C-full", cfg), progress, runtime, 42)
    hashes = source_hashes()
    hashes["src/j2_c_rewards.py"] = sha256(Path("src/j2_c_rewards.py"))
    names = ("variant", "critic_mode", "sac", "reward_version", "termination_version", "train_seed", "reward_parameters")
    contract = {key: state[key] for key in names}
    contract.update(traffic={"strategy": "train_seed_plus_episode_index_v1", "seed": 42}, source_hashes=hashes)
    historical = {**contract, "source_hashes": {**hashes, **{key: value for key, value in PRE_NATIVE_ENTRY_HASHES.items() if key in hashes},
                                                  **PRE_HYBRID_ENTRY_HASHES}}
    state.update(kind="resume", episode_boundary=True, next_traffic=episode_traffic(contract, 1),
                 replay={"size": 1, "position": 1}, contract=historical)
    validate_resume(state, contract)
    with pytest.raises(ValueError, match="source_hashes"):
        validate_resume(state, {**contract, "source_hashes": {**hashes, "src/envs/control.py": "unreviewed"}})
