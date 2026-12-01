from copy import deepcopy
import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src.agents.j2_replay import DecisionFrame, J2Replay, Transition
from src.agents.j2_sac import J2SAC, J2SACConfig
from src.envs.j2_learning import J2Collector, REWARD_VERSION, TERMINATION_VERSION
from src.envs.j2_common import J2CommonEnv
from src.envs.j2_observation import J2ObservationSnapshot
from src.j2_checkpoint import (TRAFFIC_STRATEGY, capture_rng, evaluation_payload, final_snapshot_payload,
                               read_checkpoint, require_resume, restore_rng, restore_training, resume_payload, save_checkpoint,
                               validate_resume, validate_weights)


def frame(step):
    actor = np.zeros(139, dtype=np.float32)
    critic = np.zeros(98, dtype=np.float32)
    actor[0] = critic[0] = step
    actor[-1] = critic[-1] = step % 5 / 5
    return DecisionFrame(J2ObservationSnapshot(step, step / 10, 0, actor, critic), step % 5 == 0)


def transition(step):
    return Transition(frame(step), np.array([step, 0.], dtype=np.float32), step, frame(step + 1))


@pytest.mark.parametrize("rows", (3, 11))
def test_save_replay_physical_slots_and_rng(tmp_path, rows):
    original = J2Replay(5, 31)
    for i in range(rows):
        original.add(transition(i))
    original.sample(2, "cpu")
    path = tmp_path / "replay.pt"
    state = original.state_dict()
    assert state["data"]["actor_obs"].untyped_storage().nbytes() == min(5, rows) * 139 * 4
    save_checkpoint(path, state)
    recovered = J2Replay(5, 1)
    recovered.load_state_dict(read_checkpoint(path))
    for _ in range(4):
        assert original.position == recovered.position and len(original) == len(recovered)
        assert recovered.lateral_count == original.lateral_count
        for key in original.data:
            np.testing.assert_array_equal(original.data[key][:len(original)], recovered.data[key][:len(recovered)])
        left, left_idx = original.sample(2, "cpu", return_indices=True)
        right, right_idx = recovered.sample(2, "cpu", return_indices=True)
        np.testing.assert_array_equal(left_idx, right_idx)
        assert all(torch.equal(left[key], right[key]) for key in left)
        original.add(transition(rows))
        recovered.add(transition(rows))
        rows += 1


def test_all_cpu_rng_streams_round_trip(tmp_path):
    rng = np.random.default_rng(18)
    random.seed(16)
    np.random.seed(17)
    torch.manual_seed(19)
    rng.uniform()
    state = capture_rng(rng, "cpu")
    path = tmp_path / "rng.pt"
    save_checkpoint(path, state)
    expected = random.random(), np.random.normal(), rng.uniform(), torch.rand(5)
    for _ in range(7):
        random.random()
        np.random.normal()
        torch.rand(8)
    different = np.random.default_rng(31)
    restore_rng(read_checkpoint(path), different, "cpu")
    assert expected[:3] == (random.random(), np.random.normal(), different.uniform())
    assert torch.equal(expected[3], torch.rand(5))


def test_atomic_publish_preserves_previous_on_failure(tmp_path, monkeypatch):
    latest = tmp_path / "resume-latest.pt"
    previous = tmp_path / "resume-previous.pt"
    save_checkpoint(latest, {"step": 1}, rotate=True)
    save_checkpoint(latest, {"step": 2}, rotate=True)
    assert read_checkpoint(latest)["step"] == 2 and read_checkpoint(previous)["step"] == 1

    def fail(_value, stream):
        stream.write(b"partial")
        raise OSError("interrupted")

    monkeypatch.setattr(torch, "save", fail)
    with pytest.raises(OSError, match="interrupted"):
        save_checkpoint(latest, {"step": 3}, rotate=True)
    assert read_checkpoint(latest)["step"] == 2 and read_checkpoint(previous)["step"] == 1


def test_strict_resume_and_legacy_evaluation(tmp_path):
    trainer = J2SAC("A")
    weights = evaluation_payload(trainer, {"steps": 1}, {}, 42)
    legacy = {k: v for k, v in weights.items() if k not in ("kind", "action_version", "network_version", "critic_mode")}
    legacy["version"] = 1
    assert validate_weights(legacy) == "A"
    for payload in (legacy, weights):
        with pytest.raises(ValueError, match="episode-boundary resume"):
            require_resume(payload)

    contract = {key: weights[key] for key in ("variant", "sac", "observation", "train_seed", "reward_version",
                                              "termination_version", "action_version", "network_version", "networks")}
    contract["traffic"] = {"strategy": TRAFFIC_STRATEGY, "seed": 42, "config_seed": 44001}
    replay = J2Replay(trainer.config.replay_capacity, 42)
    replay.add(Transition(frame(0), np.zeros(2), -400, None, terminated=True))
    progress = dict(steps=1, episodes=1, replay_size=1, warmup_steps=1, next_resume_step=2, next_eval_checkpoint_step=2)
    env = SimpleNamespace(observation_snapshot=lambda: None, terminations={"ego": True}, terminal_reasons={"ego": "Timeout"})
    collector = SimpleNamespace(env=env, pending=None)
    state = resume_payload(trainer, replay, progress, contract, {}, np.random.default_rng(42), "cpu", collector)
    assert state["next_traffic"] == {"strategy": TRAFFIC_STRATEGY, "seed": 43, "episode_index": 1}
    validate_resume(state, contract)
    repeated_seed = {**state, "next_traffic": {**state["next_traffic"], "seed": 42}}
    with pytest.raises(ValueError, match="next traffic state"):
        validate_resume(repeated_seed, contract)
    old_traffic = {**state, "contract": {**contract, "traffic": {"strategy": "fixed_input_config_v1", "seed": 44001}}}
    with pytest.raises(ValueError, match="Incompatible J2 full resume: traffic"):
        validate_resume(old_traffic, contract)
    for field, value in (("reward_version", REWARD_VERSION + "_other"),
                         ("termination_version", TERMINATION_VERSION + "_other"), ("variant", "B"), ("observation", {})):
        match = "Incompatible"
        altered = {**contract, field: value}
        with pytest.raises(ValueError, match=match):
            validate_resume(state, altered)
    assert set(state["optimizers"]) == {"actor", "critic", "alpha"}
    invalid = {**state, "reward_version": "old"}
    with pytest.raises(ValueError, match="reward_version"):
        validate_resume(invalid, contract)
    collector.pending = transition(1)
    with pytest.raises(RuntimeError, match="settled episode boundary"):
        resume_payload(trainer, replay, progress, contract, {}, np.random.default_rng(42), "cpu", collector)


def test_budget_cutoff_preserves_real_successor_and_has_no_timeout_penalty():
    collector = J2Collector(None)
    candidate = transition(4)
    collector.pending = candidate
    final, = collector.budget_cutoff()
    assert final.truncated and not final.terminated and final.reward == candidate.reward
    assert final.next_frame is candidate.next_frame and final.next_frame.lateral_mask
    assert not collector.budget_cutoff()


def test_mid_episode_snapshot_keeps_replay_but_rejects_full_resume(tmp_path):
    trainer = J2SAC("A")
    replay = J2Replay(trainer.config.replay_capacity, 42)
    replay.add(transition(4))
    collector = J2Collector(SimpleNamespace(
        terminations={"ego": False}, observation_snapshot=lambda: frame(6).observation,
    ))
    collector.pending = transition(5)
    replay.add(collector.budget_cutoff()[0])
    checkpoint = final_snapshot_payload(
        trainer, replay, {"steps": 2, "episodes": 0}, {"train_seed": 42}, {}, np.random.default_rng(42), "cpu", collector,
    )
    path = tmp_path / "final-training.pt"
    save_checkpoint(path, checkpoint)
    state = read_checkpoint(path)
    assert state["kind"] == "final_snapshot" and not state["episode_boundary"]
    assert state["cutoff"] == {"episode_index": 0, "next_active_step": 6, "simulation_time_s": .6}
    assert state["progress"]["steps"] == state["replay"]["size"] == 2
    data = state["replay"]["data"]
    assert data["truncated"].tolist() == [False, True]
    assert data["terminated"].tolist() == [False, False]
    assert float(data["reward"][-1]) == 5.
    np.testing.assert_array_equal(data["next_actor_obs"][-1].numpy(), frame(6).observation.actor)
    validate_weights(state, "A")
    with pytest.raises(ValueError, match="episode-boundary resume"):
        require_resume(state)


@pytest.mark.parametrize("option", ["stalled_terminate", "stalled_shadow", "stalled_block_grace_s",
                                    "stalled_match_route_links"])
def test_single_ego_does_not_accept_retired_stalled_options(option):
    with pytest.raises(TypeError, match="unexpected keyword argument"):
        J2CommonEnv(None, None, None, **{option: True})


@pytest.mark.parametrize("saved_mode", ("live", "actor_only", "live_actor"))
def test_resume_mode_must_match_saved_network(saved_mode):
    from src.j2_checkpoint import model_contract

    model = model_contract("A", critic_mode=saved_mode)
    state = dict(**model, version=2, kind="resume", episode_boundary=True, contract=model)
    for requested in ("live", "actor_only", "live_actor"):
        if requested != saved_mode:
            with pytest.raises(ValueError, match="critic_mode"):
                validate_resume(state, model_contract("A", critic_mode=requested))

@pytest.mark.parametrize("mode", ("actor_only", "live_actor"))
def test_restored_trainer_reproduces_next_update(tmp_path, mode):
    from src.j2_checkpoint import episode_traffic, model_contract

    cfg = J2SACConfig(replay_capacity=4, batch_size=2, learning_starts=0)
    trainer = J2SAC("B", cfg, critic_mode=mode)
    replay = J2Replay(4, 42)
    replay.add(transition(0))
    replay.add(Transition(frame(1), np.zeros(2), -2, None, terminated=True))
    trainer.update(replay.sample(2, "cpu"))
    contract = {**model_contract("B", critic_mode=mode),
                "traffic": {"strategy": TRAFFIC_STRATEGY, "seed": 42},
                "train_seed": 42, "reward_version": REWARD_VERSION, "termination_version": TERMINATION_VERSION,
                "sac": vars(cfg)}
    progress = dict(steps=2, episodes=1, replay_size=2, warmup_steps=0,
                    next_resume_step=4, next_eval_checkpoint_step=4)
    env = SimpleNamespace(observation_snapshot=lambda: None, terminations={"ego": True},
                          terminal_reasons={"ego": "Timeout"})
    rng = np.random.default_rng(42)
    payload = resume_payload(trainer, replay, progress, contract, {}, rng, "cpu", SimpleNamespace(env=env, pending=None))
    path = tmp_path / "resume.pt"
    save_checkpoint(path, payload)
    expected = trainer.update(replay.sample(2, "cpu"))
    restored, recovered = J2SAC("B", cfg, critic_mode=mode), J2Replay(4, 0)
    state = read_checkpoint(path)
    validate_resume(state, contract)
    assert state["next_traffic"] == episode_traffic(contract, 1)
    restore_training(state, restored, recovered)
    restore_rng(state["rng"], rng, "cpu")
    assert restored.update(recovered.sample(2, "cpu")) == expected
