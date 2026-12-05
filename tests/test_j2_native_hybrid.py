from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src.agents.j2_policy import HYBRID_VARIANT, NATIVE_HYBRID_VARIANT, J2Actor
from src.agents.j2_replay import Transition
from src.agents.j2_sac import J2SAC, J2SACConfig
from src.envs.action_history import MultiEgoActionHistory
from src.envs.delay_buffer import MultiEgoDelayBuffer
from src.envs.j2_native_observation import (
    LIVE_DIM, OTHER_START, PACKET_START, ROLE_START, LaneTraffic,
    NativeRoadContext, Neighbor, RouteLane, Scene, Status, scene_from_trace,
)
from src.envs.j2_observation import J2ObservationSnapshot
from src.envs.route_lane_plan import RouteLaneNetwork
from src.envs.j2_common import EGO_ROUTE, FROZEN_NET
from src.j2_checkpoint import evaluation_payload, model_contract, validate_weights
from src.j2_hybrid import HybridFrame, HybridReplay
from src.j2_implicit_reward import SplitDistance
from src.j2_native_hybrid import LAYOUT, NativeHybridEnv, NativeHybridReplay, PARAMETERS
from src.j2_native_rewards import VERSION, braking_margin, gap_risk, score
from src.j2_training import _policy_from_checkpoint, _resolve_reward


CLEAR = LaneTraffic(front_status=Status.EMPTY, rear_status=Status.EMPTY)


def lane(front=(), rear=()):
    return LaneTraffic(front, rear, Status.PRESENT if front else Status.EMPTY,
                       Status.PRESENT if rear else Status.EMPTY)


def scene(speed=25., distance=600., n=0, current=CLEAR, left=CLEAR, occupied=("current",)):
    ok = RouteLane(True, True, n, distance, 1, 33.33)
    return Scene({"current": ok, "left": ok, "right": RouteLane()},
                 {"current": current, "left": left, "right": LaneTraffic()}, occupied, distance, speed, (), ())


def test_safe_braking_and_shadow_rear_change_ranking():
    required, safe = braking_margin(27.5, 25., 25., 5., 4.5)
    assert required == pytest.approx(27.5)
    assert safe == pytest.approx(25.)
    assert gap_risk(27.5, 35., 25., 5., 4.5) == 1.
    front = lane((Neighbor("slow", 38., 19.),))
    gentle, _ = score(scene(speed=19., current=front))
    unsafe, _ = score(scene(speed=32., current=front))
    assert sum(gentle.values()) > sum(unsafe.values())
    rear = lane(rear=(Neighbor("fast", 12., 32.),))
    assert score(scene(left=rear))[0]["rear_following"] == 0.
    assert score(scene(left=rear, occupied=("current", "left")))[0]["rear_following"] == -.2


def test_speed_gain_checks_four_seconds_of_rear_closure_and_route_budget():
    front = lane((Neighbor("slow", 65., 14.),))
    clear, info = score(scene(current=front))
    assert clear["speed_gain"] < 0.
    assert info["feasible"] == ["left"]
    exposed = lane(rear=(Neighbor("faster", 70., 33.),))
    blocked, diagnostic = score(scene(current=front, left=exposed))
    assert diagnostic["expected_speed_mps"]["left"] > diagnostic["expected_speed_mps"]["current"]
    assert blocked["speed_gain"] == 0.
    short, metrics = score(scene(distance=180., n=1, current=front))
    assert short["route_preparation"] == pytest.approx(-.001)
    assert metrics["route_urgency"] == pytest.approx(.1)
    assert metrics["feasible"] == []
    assert score(scene(distance=180., n=0))[0]["route_preparation"] == 0.
    assert score(scene(current=front, left=LaneTraffic()))[0]["speed_gain"] == 0.


def road_context():
    network = RouteLaneNetwork(FROZEN_NET)
    plan = network.plan(EGO_ROUTE, "passenger")
    return NativeRoadContext(network, plan, SplitDistance(network, plan))


def test_route_describes_before_split_and_affected_lanes():
    ego = dict(road="E76", route_index=2, lane=0, route_node=[2, 0], lane_id="E76_0",
               lane_position_m=860., lateral_position_m=1., width_m=1.8)
    result, occupied, distance = road_context().describe(ego)
    assert distance == pytest.approx(203.08)
    assert result["current"].signed_changes == 0
    assert result["current"].next_lane_mask == 0b11
    assert result["left"].signed_changes == -1
    assert result["left"].lateral_distance == pytest.approx(22.6)
    assert result["right"].exists is False
    assert occupied == ("current", "left")


def test_fixed_roles_and_distance_sorted_unique_fill():
    ego = dict(road="E76", route_index=2, lane=0, route_node=[2, 0], lane_id="E76_0",
               lane_position_m=860., lateral_position_m=0., width_m=1.8,
               distance_d3_entry_m=208., speed_mps=22., acceleration_mps2=0.)
    frame = {"ego": ego, "vehicles": {}, "lanes": {
        "current": dict(exists=True, front=[], rear=[]),
        "left": dict(exists=True, front=None, rear=[]),
        "right": dict(exists=False, front=None, rear=None),
    }}
    pool = {f"car{i}": (float(40 - i), f"car{i}", (float(i), 1., 0., 1.)) for i in range(40)}
    traffic = scene_from_trace(frame, road_context(), pool=pool,
                               extra={"current": {"front": {"car39": Neighbor("car39", 5., 20.),
                                                           "car38": Neighbor("car38", 10., 22.)}}})
    encoded = traffic.encode()
    assert encoded[ROLE_START:OTHER_START].reshape(6, 3)[:, 2].tolist() == [3, 2, 0, 2, 1, 1]
    assert encoded[ROLE_START:ROLE_START+3].tolist() == [5., -2., 3.]
    assert encoded[OTHER_START:].reshape(24, 4)[:, 0].tolist() == list(range(38, 14, -1))


def test_actor_packet_survives_live_lane_change_and_critic_gets_live_traffic():
    env = object.__new__(NativeHybridEnv)
    env.delay_buffer = MultiEgoDelayBuffer(("ego",), observation_shape=(LAYOUT.traffic,))
    env.action_history = MultiEgoActionHistory(("ego",), observation_shape=(LAYOUT.traffic,))
    env.policy_observations = {}
    state = SimpleNamespace(active_step=0, physical_request=None, request=None, request_phase="inactive",
                            lateral_position=0., lateral_speed=0., physical_phase="settled", cycle_phase=0)
    env.control_state = lambda ego: state
    first = np.arange(LAYOUT.traffic, dtype=np.float32)
    first[PACKET_START:PACKET_START+4] = (2, 1, 0, 20)
    info = {"ego": {"status": "active", "simulation_time": 200.}}
    env._update_policy_observations({"ego": first}, info)
    update = env.delay_buffer.update
    env.delay_buffer.update = lambda key, obs: update(key, obs, delay=4)
    second = first + 500.
    second[PACKET_START:PACKET_START+4] = (2, 0, 0, 17)
    env.action_history.record("ego", (2, -5))
    state.active_step, state.cycle_phase = 1, 1
    info["ego"]["simulation_time"] = 200.1
    env._update_policy_observations({"ego": second}, info)
    observation = env.observation_snapshot()
    assert observation.observation_age == 1
    assert info["ego"]["rsu_capture_time"] == pytest.approx(200.)
    assert np.array_equal(observation.actor[:LIVE_DIM], second[:LIVE_DIM])
    assert np.array_equal(observation.actor[LIVE_DIM:LAYOUT.traffic], first[LIVE_DIM:])
    assert np.array_equal(observation.critic[:LAYOUT.traffic], second)
    assert observation.actor[LAYOUT.traffic:LAYOUT.traffic+2].tolist() == [2, -5]


def test_native_actor_twin_q_replay_and_checkpoint_contract():
    config = J2SACConfig(batch_size=2, replay_capacity=4)
    trainer = J2SAC(NATIVE_HYBRID_VARIANT, config)
    replay = NativeHybridReplay(4, 42)
    actor = np.zeros(LAYOUT.actor_dim, dtype=np.float32)
    critic = np.zeros(LAYOUT.critic_dim, dtype=np.float32)
    first = HybridFrame(J2ObservationSnapshot(0, 10., 0, actor, critic), True, (-5., 5.))
    for lateral in (-5., 5.):
        replay.add(Transition(first, np.array([.1, lateral], dtype=np.float32), .03, None, terminated=True))
    assert replay.data["next_actor_obs"][0].shape == (189,)
    assert replay.data["next_critic_obs"][0].shape == (148,)
    assert trainer.update(replay.sample(2, "cpu"))["lateral_batch_count"] == 2
    payload = evaluation_payload(trainer, {"steps": 2},
                                 {"reward_version": VERSION, "reward_parameters": PARAMETERS}, 42)
    assert validate_weights(payload) == NATIVE_HYBRID_VARIANT
    assert payload["networks"]["twin_q"][0] == 150
    assert model_contract(HYBRID_VARIANT)["networks"]["twin_q"][0] == 100
    loaded, _ = _policy_from_checkpoint(payload, "cpu", NATIVE_HYBRID_VARIANT)
    batch = torch.zeros(2, 189)
    outcome = loaded(batch, torch.tensor([True, False]), deterministic=True,
                     bounds=torch.tensor([[-5., 0.], [-5., 5.]]))
    assert outcome.action[1, 1].item() == 0.
    assert outcome.lateral_probabilities[0, 0].item() == 0.
    with pytest.raises(ValueError, match="observation version and layout"):
        J2Actor(HYBRID_VARIANT).load_state_dict(loaded.state_dict(), strict=False)
    clone = NativeHybridReplay(4, 0)
    clone.load_state_dict(replay.state_dict())
    assert clone.distribution() == replay.distribution()
    with pytest.raises(ValueError, match="observation layout"):
        clone.load_state_dict(HybridReplay(4, 0).state_dict())
    args = SimpleNamespace(variant=NATIVE_HYBRID_VARIANT)
    _resolve_reward(args, payload)
    assert args.hybrid and args.legal_actions and args.reward_version == VERSION


@pytest.mark.parametrize(("distance", "expected"), [(0., 1.), (150., .5), (300., 0.), (450., 0.)])
def test_independent_efficiency_urgency(distance, expected):
    from src.j2_native_rewards import route_and_gain

    keep_route, keep_gain, keep_u, keep_e = route_and_gain(distance, 0, 8.)
    prepare_route, prepare_gain, prepare_u, prepare_e = route_and_gain(distance, 1, 8.)
    assert keep_u == 0. and keep_route == 0.
    assert keep_e == prepare_e == pytest.approx(expected)
    assert keep_gain == prepare_gain == pytest.approx(-.008 * (1. - expected))
    assert prepare_u == pytest.approx(max(0., 1. - distance / 200.))
    assert prepare_route == pytest.approx(-.01 * prepare_u)


def test_exported_v1_metadata_and_route_onset_compatibility():
    from dataclasses import replace

    from src.j2_native_hybrid import PARAMETERS_BY_VERSION
    from src.j2_native_rewards import LEGACY_VERSION, SETTINGS, SETTINGS_BY_VERSION

    front = lane((Neighbor("slow", 65., 14.),))
    near_exit = scene(distance=180., current=front)
    before, old = score(near_exit, SETTINGS_BY_VERSION[LEGACY_VERSION])
    after, new = score(near_exit)
    assert old["feasible"] == new["feasible"] == ["left"]
    assert old["efficiency_urgency"] == 0.
    assert after["efficiency"] == before["efficiency"]
    assert after["speed_gain"] == pytest.approx(.6 * before["speed_gain"])
    offset = replace(SETTINGS, route_start_offset_m=100.)
    _, test = score(near_exit, offset)
    assert test["feasible"] == new["feasible"]  # Route shaping never widens the safety/viability screen.
    checkpoint = evaluation_payload(J2SAC(NATIVE_HYBRID_VARIANT), {"steps": 0},
                                    {"reward_version": LEGACY_VERSION,
                                     "reward_parameters": PARAMETERS_BY_VERSION[LEGACY_VERSION]}, 42)
    args = SimpleNamespace(variant=NATIVE_HYBRID_VARIANT)
    _resolve_reward(args, checkpoint)
    assert args.reward_version == LEGACY_VERSION
    assert "efficiency_start_m" not in checkpoint["reward_parameters"]["native"]
    with pytest.raises(ValueError, match="reward configuration"):
        _resolve_reward(SimpleNamespace(variant=NATIVE_HYBRID_VARIANT, reward_version=VERSION), checkpoint)



def test_v1_resume_compatibility_and_v2_reward_isolation():
    from src.j2_checkpoint import episode_traffic, source_hashes, validate_resume
    from src.j2_critic_compat import NATIVE_V1_REWARD_ENTRY_HASHES
    from src.j2_native_hybrid import PARAMETERS_BY_VERSION
    from src.j2_native_rewards import LEGACY_VERSION

    trainer = J2SAC(NATIVE_HYBRID_VARIANT, J2SACConfig(replay_capacity=2, batch_size=2))
    progress = dict(steps=1, episodes=1, warmup_steps=1, replay_size=1,
                    next_resume_step=2, next_eval_checkpoint_step=2)
    config = {"reward_version": LEGACY_VERSION, "reward_parameters": PARAMETERS_BY_VERSION[LEGACY_VERSION]}
    original = evaluation_payload(trainer, progress, config, 42)
    keys = ("variant", "critic_mode", "sac", "reward_version", "termination_version", "train_seed", "reward_parameters")
    contract = {key: original[key] for key in keys}
    contract.update(traffic={"strategy": "train_seed_plus_episode_index_v1", "seed": 42}, source_hashes=source_hashes())
    saved = {**contract, "source_hashes": {**contract["source_hashes"],
                                         **{key: digest for key, digest in NATIVE_V1_REWARD_ENTRY_HASHES.items()
                                            if key in contract["source_hashes"]}}}
    original.update(kind="resume", episode_boundary=True, contract=saved,
                    next_traffic=episode_traffic(contract, 1), replay={"size": 1, "position": 1})
    validate_resume(original, contract)
    with pytest.raises(ValueError, match="reward_version"):
        validate_resume(original, {**contract, "reward_version": VERSION, "reward_parameters": PARAMETERS})
