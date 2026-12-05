"""C-Hybrid executor with delayed role observations and Native-inspired rewards."""

from dataclasses import asdict, replace

import numpy as np

from src.envs.j2_native_observation import (
    FORWARD_RANGE_M, LIVE_DIM, MAX_NEIGHBORS, REAR_RANGE_M, VERSION as OBS_VERSION,
    NativeRoadContext, capture_scene,
)
from src.envs.j2_observation import J2ObservationSnapshot, lateral_features, native_layout
from src.j2_c_rewards import COriginalEnv, OriginalPersonalRewards, PERSONAL, REWARD_PROTOCOL
from src.j2_historical_reward import HISTORICAL_REWARD_PARAMETERS
from src.j2_hybrid import HybridDomain, HybridReplay
from src.j2_implicit_reward import SplitDistance
from src.j2_native_rewards import SETTINGS_BY_VERSION, VERSION, score


def _parameters(settings):
    native = asdict(settings)
    if settings.efficiency_start_m is None:
        # Match the versioned v1 metadata exactly.
        del native["efficiency_start_m"], native["route_start_offset_m"]
    return {"native": native, "stalled": HISTORICAL_REWARD_PARAMETERS["stalled"],
            "lane_change_accounting": "historical_pending_change_peak"}


PARAMETERS_BY_VERSION = {version: _parameters(settings) for version, settings in SETTINGS_BY_VERSION.items()}
PARAMETERS = PARAMETERS_BY_VERSION[VERSION]
LAYOUT = native_layout()


class NativeRewards(OriginalPersonalRewards):
    def __init__(self, env, settings):
        super().__init__(replace(PERSONAL, following=False, rear_following=False, efficiency=False,
                                 lane_change_weight=settings.legacy_maneuver_weight),
                         replace(REWARD_PROTOCOL, efficiency_reference_speed_mps=settings.speed_scale_mps))
        self.components += ("speed_gain",)
        self.env = env
        self.settings = settings
        self.last_diagnostics = None

    def reset(self, ego_ids):
        super().reset(ego_ids)
        self.last_diagnostics = None

    def before_step(self, conn, ego_id, control, *, execution=None):
        # The snapshot was sampled before control, at the same simulator time.
        super().before_step(conn, ego_id, control, execution=execution)
        values, self.last_diagnostics = score(self.env.native_scene, self.settings)
        self.samples[ego_id][0].update(values)
        self.following_risks[ego_id].update(following_reward=values["following"],
                                            rear_following_reward=values["rear_following"])


class NativeHybridEnv(HybridDomain, COriginalEnv):
    reward_version = VERSION

    def __init__(self, *args, reward_version=VERSION, **kwargs):
        super().__init__(*args, **kwargs)
        self.observation_version = OBS_VERSION
        self.delay_buffer.observation_shape = (LAYOUT.traffic,)
        self.action_history.observation_shape = (LAYOUT.traffic,)
        self.reward_version = reward_version
        self.reward_tracker = NativeRewards(self, SETTINGS_BY_VERSION[reward_version])
        self.reward_parameters = PARAMETERS_BY_VERSION[reward_version]
        self.native_scene = None
        self.native_context = None
        self.j2_world.runtime.update(
            reward_version=self.reward_version, reward_parameters=self.reward_parameters, observation_version=OBS_VERSION,
            observation_schema=LAYOUT.schema(), actor_observation_dim=LAYOUT.actor_dim,
            critic_observation_dim=LAYOUT.critic_dim,
            neighbor_observation=dict(forward_radius_m=FORWARD_RANGE_M, rear_radius_m=REAR_RANGE_M,
                                      maximum_neighbors=MAX_NEIGHBORS, fixed_roles=6),
        )

    def reset(self, seed=None):
        self.native_scene = self.native_context = None
        return super().reset(seed)

    OBS_SHAPE = (LAYOUT.traffic, 1)

    def _active_observation(self, ego_id):
        if self.native_context is None:
            plan = self.route_lane_plans[ego_id]
            self.native_context = NativeRoadContext(self.lane_network, plan, SplitDistance(self.lane_network, plan))
        self.native_scene = capture_scene(self, self.native_context)
        return self.native_scene.encode().reshape(self.OBS_SHAPE)

    def _update_policy_observations(self, observations, infos):
        ego = "ego"
        info = infos[ego]
        info["observation_version"] = OBS_VERSION
        self._observation_snapshot = None
        if info["status"] != "active":
            self.native_scene = None
            self.policy_observations.setdefault(ego, np.zeros(LAYOUT.actor_dim, dtype=np.float32))
            info.update(observation_ready=False, observation_age=None, sampled_delay=None, received_packet=False)
            return
        live = observations[ego].reshape(-1)
        receive = self.delay_buffer.update if ego in self.delay_buffer.active else self.delay_buffer.activate
        delayed = receive(ego, live)
        state = self.control_state(ego)
        controls = lateral_features(state)
        actor = np.concatenate((self.action_history.encode(ego, delayed.observation, delayed.age), controls))
        actor[:LIVE_DIM] = live[:LIVE_DIM]
        critic = np.concatenate((live, controls))
        actor.setflags(write=False)
        critic.setflags(write=False)
        time = info["simulation_time"]
        self._observation_snapshot = J2ObservationSnapshot(state.active_step, time, delayed.age, actor, critic)
        self.policy_observations[ego] = actor
        info.update(observation_ready=True, observation_age=delayed.age, sampled_delay=delayed.sampled_delay,
                    received_packet=delayed.received_packet, rsu_capture_time=time - .1 * delayed.age,
                    remaining_d3_entry_distance_m=float(live[0]))

    def step(self, actions):
        self.reward_tracker.last_diagnostics = None
        observations, rewards, terminated, truncated, infos = super().step(actions)
        diagnostics = self.reward_tracker.last_diagnostics
        if diagnostics is not None:
            infos["ego"]["native_reward_state"] = diagnostics
        return observations, rewards, terminated, truncated, infos


class NativeHybridReplay(HybridReplay):
    SHAPES = {**HybridReplay.SHAPES, **dict.fromkeys(("actor_obs", "next_actor_obs"), (LAYOUT.actor_dim,)),
              **dict.fromkeys(("critic_obs", "next_critic_obs"), (LAYOUT.critic_dim,))}

    def state_dict(self):
        return {**super().state_dict(), "observation_version": OBS_VERSION}

    def load_state_dict(self, state):
        if state.get("observation_version") != OBS_VERSION:
            raise ValueError("Incompatible C-Hybrid-Native Replay observation layout")
        super().load_state_dict(state)
