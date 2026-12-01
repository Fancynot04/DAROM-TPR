"""Collect rule-expert requests or evaluate a deterministic BC actor on one frozen J2 case."""
import argparse
from collections import Counter
from dataclasses import replace
from contextlib import ExitStack
import gzip
import json
from pathlib import Path

import numpy as np
import torch

from src.envs.control import parse_action
from src.envs.j2_observation import HISTORY_END, TRAFFIC_DIM
from src.envs.j2_driving_evaluation import DrivingEvaluation
from src.experiment_tracking import sha256
from src.j2_effectiveness_evaluate import rollout
from src.j2_first_legal import map_proposal
from src.j2_bc_expert import EXPERTS, PilotEnv, contract
from src.j2_bc import load_actor
from src.j2_lane_effectiveness import evaluate_archives, rows, write
from src.j2_driving_behavior import topology_transitions
from src.j2_training import policy_action


def run(config, binary, output, route_sha, split, checkpoint=None, *, expert="v1", shadow_expert=None, diagnostic=False, expert_component=None):
    if shadow_expert and not checkpoint:
        raise ValueError("Shadow expert requires a driving Actor")
    if expert_component and (not checkpoint or expert_component not in ("longitudinal", "lateral") or split != "eval"):
        raise ValueError("Crossed control requires a frozen evaluation Actor and one expert component")
    if expert_component and shadow_expert:
        raise ValueError("Shadow diagnostics require the Actor driving both components")
    label, rules, request = EXPERTS[expert]
    history = np.zeros((20, 2), dtype=np.float32)
    output.mkdir(parents=True, exist_ok=False)
    env = PilotEnv(config, binary, output / "sumo", route_sha256=route_sha,
                   driving_evaluation=DrivingEvaluation(output / "driving"))
    seed = env.j2_world.config_seed
    if split != "eval" and (checkpoint or 22001 <= seed <= 22050):
        raise ValueError("Invalid dataset role or reserved evaluation seed")
    actor = None
    if checkpoint:
        actor, metadata = load_actor(checkpoint)
        if seed in metadata["fit_seeds"] or route_sha in metadata["fit_routes"]:
            raise ValueError("Evaluation case overlaps the fitted dataset")
    samples, pending = [], {}
    counts = Counter()
    e75_speeds = []
    discounted = 0.

    def decide(frame):
        if diagnostic or shadow_expert:
            pending["diagnostic"] = dict(step=frame.observation.active_step, time=frame.observation.simulation_time,
                observation_age=frame.observation.observation_age, delayed=frame.observation.actor[3:93].tolist(),
                live=frame.observation.critic[3:93].tolist(), bounds=frame.bounds)
        if expert_component or shadow_expert:
            obs = frame.observation.actor
            expected = history.copy()
            expected[min(frame.observation.observation_age, 20):] = 0
            if not np.array_equal(obs[TRAFFIC_DIM:HISTORY_END].reshape(20, 2), expected):
                raise ValueError("Observation history disagrees with previously executed mixed requests")
        if expert_component:
            with torch.inference_mode():
                observation = torch.tensor(frame.observation.actor).unsqueeze(0)
                due = torch.tensor([frame.lateral_mask], dtype=torch.bool)
                proposal = actor(observation, due, deterministic=True).raw_action[0].numpy().copy()
            accel, direction, _ = request(env, frame)
            if expert_component == "longitudinal":
                proposal[0] = np.clip(accel, -5., 5.)
            else:
                proposal[1] = 5. * direction
            return map_proposal(frame, proposal)
        if actor is not None:
            mapped = policy_action(actor, frame, "cpu", deterministic=True)
            if shadow_expert:
                a, d, valid = EXPERTS[shadow_expert][2](env, frame)
                probe = replace(frame, mapping_log={})
                proposal = np.asarray([np.clip(a, -5, 5), 5*d], dtype=np.float32)
                pending["diagnostic"].update(obs_actor=frame.observation.actor.tolist(), lateral_mask=frame.lateral_mask,
                    road=env.control_state("ego").road, lane=env.world.conn.vehicle.getLaneIndex("ego"),
                    actor_raw=[float(mapped[0]),frame.mapping_log["before"]])
                pending["diagnostic"]["shadow"] = dict(expert=EXPERTS[shadow_expert][0], raw=[a,d],
                    mapped=map_proposal(probe, proposal).tolist(), lat_valid=valid)
            return mapped
        obs = frame.observation.actor.tolist()
        accel, direction, valid = request(env, frame)
        proposal = np.array([np.clip(accel, -5, 5), direction * 5], dtype=np.float32)
        mapped = map_proposal(frame, proposal)
        pending.update(episode_id=f"{split}-{seed}", seed=seed, step=frame.observation.active_step,
                       time=frame.observation.simulation_time, obs_actor=obs, raw_request=[accel, direction],
                       mapped_request=mapped.tolist(), bounds=list(frame.bounds), lateral_mask=frame.lateral_mask,
                       lateral_class=parse_action(mapped)[1] if valid else None, lon_valid=True, lat_valid=valid,
                       label_source=label)
        return mapped

    def feedback(frame, result, record):
        nonlocal discounted
        # Include every simulator tick, including a terminal tick without a submitted action.
        discounted += .999 ** frame.observation.active_step * result.reward
        if not result.advanced:
            return
        if expert_component or shadow_expert:
            history[1:] = history[:-1].copy()
            history[0] = result.action
        trace = result.info["control_trace"]
        if diagnostic or shadow_expert:
            collisions = [vars(c) for c in env.world.conn.simulation.getCollisions() if "ego" in (c.collider, c.victim)]
            diag.write(json.dumps(dict(**pending["diagnostic"], actual=trace, intent=record["intent"],
                                       mapping=frame.mapping_log, collisions=collisions)) + "\n")
        if trace["road"] == "E75":
            e75_speeds.append(trace["speed_mps"])
        counts["limited_accel_steps"] += abs(trace["commanded_acceleration_mps2"] - trace["requested_acceleration_mps2"]) > 1e-5
        counts["following_brake_steps"] += bool(trace["leader_id"] is not None and result.action[0] < 0)
        counts["free_steps"] += trace["leader_id"] is None
        if actor is None:
            samples.append(dict(pending, feedback=dict(trace=trace, intent=record["intent"], events=record["events"],
                                                       time=result.info["simulation_time"])))

    try:
        with ExitStack() as stack:
            if diagnostic or shadow_expert:
                diag = stack.enter_context(gzip.open(output / "diagnostic.jsonl.gz", "wt"))
            log, steps = rollout(env, output, decide, feedback)
        summary = log.summary(env, 1, steps)
        runtime = dict(env.j2_world.runtime)
    finally:
        env.close()
    folder, = (output / "driving").glob("episode-*")
    events = rows(folder, "events")
    connections = topology_transitions(rows(folder, "trajectory"))
    evaluate_archives(output / "effectiveness", episode_roots=(output / "driving",))
    summary.update(controller=actor.variant if actor else label, split=split, seed=seed, runtime=runtime,
                   bc_contract=contract(), expert=rules if actor is None else None,
                   checkpoint_sha256=sha256(checkpoint) if actor else None,
                   discounted_return=discounted, gamma=.999, diagnostics=dict(counts),
                   e75_steps=len(e75_speeds), e75_speed_sum=sum(e75_speeds),
                   connections=len(connections), exited_e75=any(x["source"].startswith("E75_") for x in connections),
                   completed_events=sum(e["event_status"] == "completed" and not e["unknown_reason"] for e in events),
                   overtakes=sum(bool(m["passed"]) for m in rows(folder, "maneuvers")))
    if expert_component:
        summary.update(expert_component=expert_component, component_expert=label)
    if actor is None:
        with gzip.open(output / "samples.jsonl.gz", "wt") as stream:
            for row in samples:
                row.pop("diagnostic", None)
                row["terminal_reason"] = summary["terminal_reason"]
                stream.write(json.dumps(row, allow_nan=False) + "\n")
    write(output / "summary.json", summary)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("config", "sumo-binary", "output"):
        p.add_argument("--" + key, required=True, type=Path)
    p.add_argument("--route-sha256", required=True)
    p.add_argument("--split", required=True, choices=("train", "val", "eval"))
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--expert", choices=EXPERTS, default="v1")
    p.add_argument("--expert-component", choices=("longitudinal", "lateral"))
    p.add_argument("--shadow-expert", choices=EXPERTS)
    p.add_argument("--diagnostic", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(1)
    run(a.config, a.sumo_binary, a.output, a.route_sha256, a.split, a.checkpoint, expert=a.expert, shadow_expert=a.shadow_expert, diagnostic=a.diagnostic, expert_component=a.expert_component)


if __name__ == "__main__":
    main()
