
"""独立评估双 Ego CTDE-MASAC 策略。"""

import argparse
import random
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from src.envs.j2_common import add_j2_rollout_arguments, run_j2_rollout
from src.envs.multi_ego_env import MultiEgoEnv
from src.envs.control import LaneChangeRequest, add_lane_change_request_arguments, resolve_lane_change_request
from src.envs.sumo_world import DUAL_EGO_ROUTES, STEP_LENGTH_S, SUMO_DIR, checkpoint_scenario
from src.envs.stalled import stalled_block_grace_for_version
from src.envs.route_preparation import checkpoint_preparation_settings
from src.rewards.masac import (
    LEGACY_LANE_CHANGE_WEIGHT, LEGACY_MASAC_ENV_VERSION, LEGACY_MASAC_REWARD_PROTOCOL, MASACRewardConfig,
    MASACRewardProtocol, MASAC_ENV_VERSION, SUPPORTED_MASAC_ENV_VERSIONS, TARGET_EXIT_DIM,
)
from src.visualization.gui_camera import (
    update_gui_camera,
)
from src.agents.masac import MultiAgentGaussianActor
from train_masac import snapshot, AGENT_IDS
from src.evaluation_metrics import (
    AgentMetrics, BrakingResponse, aggregate, joint_record, lane_end_arrival_fields, REFERENCE_COMMIT, wilson,
)
from src.evaluation_warnings import read_sumo_warnings
from src.evaluation_trajectory import EvaluationTrajectory
from src.experiment_tracking import sha256, git_metadata, evaluation_fingerprint, runtime_versions
from src.evaluation_results import write_results, EVALUATION_PROTOCOL_VERSION
from sumolib import checkBinary




@torch.inference_mode()
def evaluate(args):
    if run_j2_rollout(args):
        return
    if args.episodes <= 0 or args.max_steps <= 0:
        raise ValueError("episodes and max_steps must be positive")
    checkpoint = torch.load(
        args.checkpoint,
        map_location="cpu",
        weights_only=True,
    )

    if tuple(checkpoint["agent_ids"]) != AGENT_IDS:
        raise ValueError("Checkpoint agent IDs mismatch")

    reward_config = checkpoint.get("config", {})
    trained_interval = reward_config.get("decision_interval_steps", 1)
    decision_interval = getattr(args, "decision_interval_steps", None)
    if decision_interval is None:
        decision_interval = trained_interval
    if decision_interval < 1:
        raise ValueError("decision_interval_steps must be positive")
    shared_decisions = trained_interval > 1 and decision_interval > 1
    components = reward_config.get("reward_components")
    env_version = reward_config.get("masac_env_version") if components is not None else None
    if components is not None and env_version not in SUPPORTED_MASAC_ENV_VERSIONS:
        raise ValueError(
            "Checkpoint has a different MASAC environment version. "
            "Evaluate it with its original training code and observation semantics."
        )
    protocol_settings = reward_config.get("reward_protocol")
    if protocol_settings is None:
        reward_protocol = LEGACY_MASAC_REWARD_PROTOCOL
        route_guidance_rules = []
        if components is not None:
            components = {**components, "route_guidance": False}
    else:
        reward_protocol = MASACRewardProtocol.from_checkpoint(protocol_settings)
        route_guidance_rules = reward_config["route_guidance_rules"]
    preparation_settings = checkpoint_preparation_settings(reward_config.get("route_preparation_settings"))
    safety_reward = {"lane_change_weight": LEGACY_LANE_CHANGE_WEIGHT, **reward_config.get("safety_reward", {})}
    if components is not None:
        components = {"rear_following": False, **components}
        components["route_preparation"] = (
            preparation_settings is not None and components.get("route_preparation", False)
        )
    actor_leader_features = reward_config.get("actor_leader_features", False)
    actors = MultiAgentGaussianActor(
        ego_ids=AGENT_IDS,
        nav_dim=TARGET_EXIT_DIM if components is not None else 0,
        actor_leader_features=actor_leader_features,
    )
    actors.load_state_dict(
        checkpoint["actors"],
        strict=True,
    )
    actors.eval()

    gui_enabled = bool(getattr(args, "gui", False))
    record_trajectory = getattr(args, "trajectory", True)
    stalled_terminate = getattr(args, "stalled_terminate", None)
    if stalled_terminate is None:
        stalled_terminate = reward_config.get("stalled_terminate", False)
    gated_ego = getattr(args, "lane_change_gate", "off")
    gated_egos = AGENT_IDS if gated_ego == "both" else (() if gated_ego == "off" else (gated_ego,))

    trained_lane_change_request = LaneChangeRequest.from_checkpoint(reward_config)
    env = MultiEgoEnv(
        lane_change_request=resolve_lane_change_request(args, trained_lane_change_request),
        scenario=getattr(args, "scenario", None) or checkpoint_scenario(reward_config),
        collect_metrics=True,
        collect_control_trace=record_trajectory,
        stalled_shadow=record_trajectory,
        usp_enabled=bool(
            reward_config.get("usp", False)
        ),
        usp_penalty=float(
            reward_config.get("usp_penalty", 0.02)
        ),
        gui=gui_enabled,
        reward_config=(
            MASACRewardConfig(**components, **safety_reward)
            if components is not None else None
        ),
        reward_protocol=reward_protocol,
        route_guidance_rules=route_guidance_rules,
        route_preparation_settings=preparation_settings,
        # Checkpoints written before the timeout became configurable used 4,000 steps.
        max_active_steps=reward_config.get("max_active_steps", 4000),
        stalled_terminate=stalled_terminate,
        stalled_block_grace_s=stalled_block_grace_for_version(
            env_version, reward_config.get("stalled_block_grace_s"),
        ),
        stalled_match_route_links=env_version == MASAC_ENV_VERSION,
        legacy_route_semantics=components is None or env_version == LEGACY_MASAC_ENV_VERSION,
        actor_leader_features=actor_leader_features,
        lane_change_gate_egos=gated_egos,
    )

    records = []
    sumo_version = None
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if getattr(args, "sumo_lanechange_output", False):
        env.sumo_lanechange_dir = output.parent / "sumo_lanechanges"
        env.sumo_lanechange_dir.mkdir(exist_ok=False)
    warning_logs = TemporaryDirectory(prefix="sumo-warnings-", dir=output.parent)
    env.sumo_warning_log_dir = Path(warning_logs.name)
    trajectory = None
    trajectory_metadata = None

    try:
        if record_trajectory:
            trajectory = EvaluationTrajectory(Path(warning_logs.name) / "trajectory.partial.gz", AGENT_IDS)
        for episode in range(args.episodes):
            seed = args.seed_start + episode
            random.seed(seed)
            torch.manual_seed(seed)
            np.random.seed(seed)
            observations, _ = env.reset(seed=seed)
            sumo_version = list(env.world.conn.getVersion())
            if trajectory is not None:
                trajectory.reset(seed, sumo_version)
            
            # GUI：定位到已经出发的 Ego
            if gui_enabled:
                update_gui_camera(
                    env.world.conn,
                    focus=getattr(args, "gui_focus", "all"),
                    margin=getattr(args, "gui_margin", 60.0),
                )

            outcomes = {}
            metrics = {ego_id: AgentMetrics() for ego_id in AGENT_IDS}
            braking = {ego_id: BrakingResponse() for ego_id in AGENT_IDS}
            agent_records = {}
            rewards_total = {
                ego_id: 0.0 for ego_id in AGENT_IDS
            }
            usp_steps = {
                ego_id: 0 for ego_id in AGENT_IDS
            }

            usp_returns = {
                ego_id: 0.0 for ego_id in AGENT_IDS
            }
            held_acceleration = {}
            decision_counts = dict.fromkeys(AGENT_IDS, 0)
            gate_counts = {ego_id: Counter() for ego_id in gated_egos}
            decision_age = decision_interval
            previous_mask = np.zeros(len(AGENT_IDS), dtype=np.float32)

            for step in range(args.max_steps):
                policy_obs, _, active_mask = snapshot(
                    env, observations
                )

                decision_ids = set()
                shared_due = shared_decisions and (
                    decision_age == decision_interval or np.any(active_mask > previous_mask)
                )
                if decision_interval == 1 or shared_due:
                    actions_tensor, _ = actors(
                        torch.from_numpy(policy_obs[None]),
                        torch.from_numpy(active_mask[None]),
                        deterministic=not args.stochastic,
                    )
                    joint_actions = actions_tensor[0].cpu().numpy()
                    actions = {
                        ego_id: joint_actions[i].tolist()
                        for i, ego_id in enumerate(AGENT_IDS)
                        if active_mask[i] == 1
                    }
                    decision_ids.update(actions)
                    if shared_due:
                        held_acceleration.update({key: action[0] for key, action in actions.items()})
                        decision_age = 0
                else:
                    actions = {}
                    for i, ego_id in enumerate(AGENT_IDS):
                        if not active_mask[i]:
                            continue
                        if not shared_decisions and env.active_steps[ego_id] % decision_interval == 0:
                            action, _ = actors.actors[ego_id](
                                torch.from_numpy(policy_obs[i:i + 1]),
                                deterministic=not args.stochastic,
                            )
                            actions[ego_id] = action[0].cpu().tolist()
                            held_acceleration[ego_id] = actions[ego_id][0]
                            decision_ids.add(ego_id)
                        else:
                            actions[ego_id] = [held_acceleration[ego_id], 0.0]
                for ego_id in decision_ids:
                    decision_counts[ego_id] += 1
                decision_age += 1
                previous_mask = active_mask
                
                
                # 仅在第一个评估回合采样打印，避免日志过多
                if getattr(args, "trace", False) and episode == 0 and step % 100 == 0:
                    for i, ego_id in enumerate(AGENT_IDS):
                        if active_mask[i] == 0:
                            continue

                        # 控制台诊断沿用累计行驶距离、车道索引、速度。
                        distance, lane, speed = observations[ego_id][0]

                        acc, lateral = actions[ego_id]

                        print(
                            f"TRACE step={step} "
                            f"ego={ego_id} "
                            f"distance={distance:.1f} "
                            f"lane={int(lane)} "
                            f"speed={speed:.2f} "
                            f"acc={acc:+.2f} "
                            f"lateral={lateral:+.2f}",
                            flush=True,
                        )


                if trajectory is not None:
                    positions_before = trajectory.positions(env.world.conn.vehicle, actions)
                (
                    observations,
                    rewards,
                    terminations,
                    truncations,
                    infos,
                ) = env.step(actions)
                for ego_id, counts in gate_counts.items():
                    gate = infos[ego_id].get("lane_change_gate")
                    if gate is not None:
                        counts["checked"] += 1
                        if gate["blocked_by"]:
                            counts["blocked"] += 1
                            counts.update(gate["blocked_by"])
                if trajectory is not None:
                    trajectory.step(env, step + 1, actions, positions_before, rewards, infos, outcomes,
                                    decision_ids=decision_ids)
                if getattr(args, "trace", False) and episode == 0:
                    for ego_id, info in infos.items():
                        values = info.get("reward_components")
                        if values is not None and (
                            step % 100 == 0 or values["task"] or values["merge"] or values["route_guidance"]
                        ):
                            print(f"TRACE step={step} ego={ego_id} reward_components={values}", flush=True)
                
                
                # GUI 镜头更新与播放速度控制
                if gui_enabled:

                    # 每 5 个 SUMO 步更新一次镜头
                    if step % 5 == 0:
                        update_gui_camera(
                            env.world.conn,
                            focus=getattr(
                                args, "gui_focus", "all"
                            ),
                            margin=getattr(
                                args, "gui_margin", 60.0
                            ),
                        )

                    # 单位：毫秒
                    delay_ms = getattr(
                        args, "gui_delay", 50
                    )

                    if delay_ms > 0:
                        time.sleep(delay_ms / 1000.0)

                for ego_id in AGENT_IDS:
                    if ego_id not in outcomes:
                        sample = infos[ego_id]["evaluation_metrics"]
                        braking[ego_id].observe(sample, actions.get(ego_id), infos[ego_id].get("following_risks"))
                        metrics[ego_id].observe(
                            sample,
                            terminations[ego_id] or truncations[ego_id],
                        )
                    
                    rewards_total[ego_id] += float(
                        rewards[ego_id]
                    )
                    
                    usp_value = float(
                        infos[ego_id].get("usp_reward", 0.0)
                    )

                    usp_returns[ego_id] += usp_value

                    if usp_value < 0:
                        usp_steps[ego_id] += 1

                    if (
                        ego_id not in outcomes
                        and (
                            terminations[ego_id]
                            or truncations[ego_id]
                        )
                    ):
                        reason = infos[ego_id].get("terminal_reason")
                        agent_records[ego_id] = metrics[ego_id].finish(reason, rewards_total[ego_id])
                        agent_records[ego_id].update(braking[ego_id].result())
                        
                        agent_records[ego_id]["usp_steps"] = (
                            usp_steps[ego_id]
                        )

                        agent_records[ego_id]["usp_reward_total"] = (
                            usp_returns[ego_id]
                        )
                        outcomes[ego_id] = reason
                    
                    

                if len(outcomes) == len(AGENT_IDS):
                    break

            else:
                details = {}

                for ego_id in AGENT_IDS:
                    state = env.egos[ego_id].state

                    details[ego_id] = {
                        "status": state.status,
                        "depart_time": state.depart_time,
                        "active_steps": env.active_steps[ego_id],
                        "road_id": state.road_id,
                        "terminated": env.terminations[ego_id],
                        "terminal_reason": env.terminal_reasons[ego_id],
                    }

                raise RuntimeError(
                    f"Evaluation seed {seed}: incomplete episode\n"
                    f"SUMO time: {env.world.conn.simulation.getTime():.1f}\n"
                    f"Recorded outcomes: {outcomes}\n"
                    f"Agent states: {details}"
                )

            warning_path = env.world.warning_log
            step_length = env.world.step_length
            env.close()  # Flush SUMO's warning log before classifying this episode.
            warnings = read_sumo_warnings(warning_path, step_length)
            for ego_id, agent in agent_records.items():
                if ego_id in gate_counts:
                    agent["lane_change_gate"] = {
                        key: gate_counts[ego_id][key] for key in ("checked", "blocked", "front", "rear")
                    }
                vehicle_warnings = None if warnings is None else warnings.get(ego_id, {})
                blocks = None if vehicle_warnings is None else vehicle_warnings.get("lane_end_blocks", [])
                agent.update(lane_end_arrival_fields(agent["raw_arrival"], None if blocks is None else bool(blocks)))
                agent["lane_end_blocks"] = blocks
                agent["sumo_emergency_braking_warnings"] = (
                    None if vehicle_warnings is None else vehicle_warnings.get("emergency_braking_warnings", [])
                )

            both_success = all(
                agent_records[ego_id]["success"]
                for ego_id in AGENT_IDS
            )

            episode_summary = env.reward_summary()
            preparation_diagnostics = episode_summary.get("route_preparation_diagnostics", {})
            for ego_id, diagnostics in preparation_diagnostics.items():
                agent_records[ego_id]["route_preparation"] = diagnostics
            record = {
                "seed": seed,
                "global_steps": step + 1,
                "agent_steps_sum": sum(r["agent_steps"] for r in agent_records.values()),
                "actor_decisions": decision_counts,
                "per_agent": agent_records,
                "joint": joint_record(agent_records),
                "steps": step + 1,
                "outcomes": outcomes,
                "rewards": rewards_total,
                "both_success": both_success,
                "traffic_sumo_warnings": (None if warnings is None else {
                    vehicle_id: events for vehicle_id, events in warnings.items() if vehicle_id not in AGENT_IDS
                }),
                **episode_summary,
            }
            records.append(record)

            print(
                f"seed={seed} "
                f"outcomes={outcomes} "
                f"both_success={both_success}",
                flush=True,
            )

        if trajectory is not None:
            trajectory.close()
            trajectory_metadata = trajectory.publish(output)
    finally:
        try:
            env.close()
        finally:
            try:
                if trajectory is not None:
                    trajectory.close()
            finally:
                warning_logs.cleanup()

    per_agent = {ego_id: aggregate([r["per_agent"][ego_id] for r in records])
                 for ego_id in AGENT_IDS}
    summary = {
        "metric_version": "homogeneous-dual-ego-v1",
        "evaluation_protocol_version": EVALUATION_PROTOCOL_VERSION,
        "checkpoint_sha256": sha256(args.checkpoint),
        "evaluation_code_sha256": evaluation_fingerprint(),
        "runtime_versions": runtime_versions(),
        "git": git_metadata(),
        "training_seed": checkpoint.get("config", {}).get("seed"),
        "training_config": checkpoint.get("config", {}),
        "reward_protocol": asdict(reward_protocol) if components is not None else None,
        "safety_reward": safety_reward if components is not None else None,
        "route_guidance_rules": route_guidance_rules,
        "route_preparation": {
            "enabled_in_checkpoint": bool(components and components["route_preparation"]),
            "settings": preparation_settings,
        },
        "checkpoint_git": checkpoint.get("git"),
        "checkpoint_source_sha256": checkpoint.get("source_sha256"),
        "trainer_config": checkpoint.get("trainer_config"),
        "sumo_version": sumo_version,
        "environment": {
            "sumo_binary_sha256": sha256(checkBinary("sumo")),
            "scenario": env.scenario, "agent_ids": list(AGENT_IDS), "requested_speed_mode": env.speed_mode,
            "actual_speed_modes": {key: sorted({mode for record in records for mode in record["per_agent"][key]["speed_modes"]}) for key in AGENT_IDS},
            "step_length_s": STEP_LENGTH_S, "max_steps": args.max_steps,
            "decision_interval_steps": decision_interval,
            "decision_interval_s": decision_interval * STEP_LENGTH_S,
            "decision_clock": "shared_with_activation_boundary" if shared_decisions else "per_ego",
            "net_sha256": sha256(SUMO_DIR / "Antwerp.net.xml"),
            "route_sha256": sha256(env.route_file),
            "stopped_speed_threshold_mps": 0.5,
            "disable_teleport": True,
            "max_active_steps": env.max_active_steps,
            "stalled_terminate": stalled_terminate,
            "emergency_braking_terminate": True,
            "masac_env_version": env_version,
            "stalled_block_grace_s": env.stalled_block_grace_s,
            "lane_change_request": env.lane_change_request.settings(),
            "sumo_lanechange_output": (
                "sumo_lanechanges/seed-{seed}.xml" if env.sumo_lanechange_dir is not None else None
            ),
            "checkpoint_lane_change_request": trained_lane_change_request.settings(),
            "lane_change_gate": {
                "ego_ids": list(gated_egos),
                "settings": asdict(env.lane_change_gate) if gated_egos else None,
            },
        },
        "reference_commit": REFERENCE_COMMIT,
        "rate_unit": "fraction for legacy success_rates/joint_success_rate; percent in per_agent/joint",
        "stochastic": args.stochastic,
        "protocol": {
            "speed": "valid pre-step TraCI speed; episode means equally weighted",
            "first_brake": {
                "acceleration_threshold_mps2": BrakingResponse.BRAKE_THRESHOLD_MPS2,
                "risk": "positive TTC risk on true pre-step state while the following module is enabled",
                "window": "first contiguous TTC-risk encounter",
                "time": "applied request at pre-step (including held acceleration), measurement at post-step; null when unobserved",
            },
            "jerk": "absolute measured acceleration difference / simulation dt; exclude first and terminal transitions",
            "hard_braking": "valid post-step acceleration <= -4.5 m/s^2, including terminal",
            "success": "Arrived",
            "lane_end_block_free_arrival": (
                "Arrived without a SUMO lane-end emergency stop reporting no connection to the next edge; "
                "group warnings for the same vehicle and lane within one simulation step"
            ),
            "joint_continuous": "equal agents within episode, then equal valid episodes",
            "global_steps": "env.step calls, excludes reset bootstrap simulation steps",
            "agent_steps_sum": "sum of environment active_steps (actions applied); excludes pre-step Missed Exit",
            "actor_decisions": "per-Ego decisions before env.step, including decisions invalidated by pre-step termination",
            "missing": "JSON null / CSV empty; separate speed, jerk, braking and event sample counts",
        },
        "seed_start": args.seed_start,
        "actor_sampling_order": list(AGENT_IDS),
        "global_steps": sum(r["global_steps"] for r in records),
        "agent_steps_sum": sum(r["agent_steps_sum"] for r in records),
        "actor_decisions": {ego_id: sum(r["actor_decisions"][ego_id] for r in records) for ego_id in AGENT_IDS},
        "per_agent": per_agent,
        "joint": aggregate([r["joint"] for r in records]),
        "checkpoint": str(args.checkpoint),
        "training_step": checkpoint["global_step"],
        "episodes": len(records),
        "trajectory": trajectory_metadata,
        "success_rates": {},
        "success_rates_stats": {key: wilson(sum(r["per_agent"][key]["success"] for r in records), len(records), scale=1) for key in AGENT_IDS},
        "joint_success_rate_stats": wilson(sum(r["both_success"] for r in records), len(records), scale=1),
        "outcome_counts": {},
        "joint_success_rate": float(
            np.mean([
                r["both_success"] for r in records
            ])
        ),
        "records": records,
    }

    for ego_id in AGENT_IDS:
        reasons = Counter(
            r["outcomes"][ego_id]
            for r in records
        )

        summary["outcome_counts"][ego_id] = dict(reasons)
        summary["success_rates"][ego_id] = (
            per_agent[ego_id]["success_rate"] / 100
        )

    write_results(output, summary)

    print("\n===== MASAC Evaluation =====")
    print("Training step:", checkpoint["global_step"])
    print("Episodes:", len(records))
    print("Success rates:", summary["success_rates"])
    print("Joint success:", summary["joint_success_rate"])
    for label, result in (*per_agent.items(), ("joint", summary["joint"])):
        rate = result["lane_end_block_free_arrival_rate"]
        clean_rate = "unknown" if rate is None else f"{rate:.2f}%"
        episodes = result["episodes"]
        arrivals = result["raw_arrival_rate_stats"]["numerator"]
        clean_arrivals = result["lane_end_block_free_arrivals"]
        print(f"{label} arrival={result['raw_arrival_rate']:.2f}% ({arrivals}/{episodes}) "
              f"lane_end_block_free_arrival={clean_rate} ({clean_arrivals}/{episodes} verified) "
              f"arrivals_after_lane_end_block={result['arrivals_after_lane_end_block']} "
              f"unclassified={result['lane_end_block_free_arrival_unknown_episodes']}")
    print("Outcome counts:", summary["outcome_counts"])
    print("Report:", output)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--checkpoint"
    )
    parser.add_argument(
        "--episodes", type=int, default=5
    )
    parser.add_argument(
        "--seed-start", type=int, default=200001
    )
    parser.add_argument(
        "--max-steps", type=int, default=4500
    )
    parser.add_argument(
        "--decision-interval-steps", type=int,
        help="SUMO steps between Actor decisions (default: the checkpoint's interval)",
    )
    parser.add_argument(
        "--output",
        default="runs/masac_eval/summary.json",
    )
    
    parser.add_argument(
        "--stochastic",
        action="store_true",
        help="Sample stochastic Actor actions for diagnosis",
    )
    
    # 场景配置
    parser.add_argument(
        "--scenario",
        choices=DUAL_EGO_ROUTES,
        help="Override the checkpoint scenario for this evaluation",
    )

    # 是否启用 GUI
    parser.add_argument(
        "--gui",
        action="store_true",
    )

    # 镜头模式
    parser.add_argument(
        "--gui-focus",
        choices=["all", "ego_1", "ego_2"],
        default="all",
    )

    # Ego 周围的显示范围，单位米
    parser.add_argument(
        "--gui-margin",
        type=float,
        default=60.0,
    )

    # 每个控制步的播放延迟，单位毫秒
    parser.add_argument(
        "--gui-delay",
        type=int,
        default=50,
    )

    parser.add_argument("--stalled-terminate", action=argparse.BooleanOptionalAction, default=None,
                        help="Override the checkpoint's Stalled-v1 termination setting")
    parser.add_argument("--lane-change-gate", choices=("off", *AGENT_IDS, "both"), default="off",
                        help="Apply the entry gate to selected Egos using current TraCI observations")
    parser.add_argument("--trace", action="store_true", help="Print first episode trace")
    parser.add_argument("--trajectory", action=argparse.BooleanOptionalAction, default=True,
                        help="Save a gzip JSONL trajectory for every evaluation episode")
    parser.add_argument("--sumo-lanechange-output", action="store_true",
                        help="Save native SUMO lane-change XML for each seed next to the report")
    add_lane_change_request_arguments(parser)
    add_j2_rollout_arguments(parser)
    args = parser.parse_args()
    if args.checkpoint is None and args.j2_config is None:
        parser.error("--checkpoint is required for checkpoint evaluation")

    if args.max_steps <= 0:
        parser.error("--max-steps must be positive")
    if args.decision_interval_steps is not None and args.decision_interval_steps <= 0:
        parser.error("--decision-interval-steps must be positive")
    if args.episodes <= 0:
        parser.error("--episodes must be positive")
    if args.gui_margin <= 0:
        parser.error("--gui-margin must be positive")
    if args.gui_delay < 0:
        parser.error("--gui-delay must be >= 0")

    evaluate(args)
