"""Collect rule-expert requests or evaluate a deterministic BC actor on one frozen J2 case."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path

import numpy as np
import torch

from src.envs.control import parse_action
from src.envs.j2_driving_evaluation import DrivingEvaluation
from src.experiment_tracking import sha256
from src.j2_effectiveness_evaluate import rollout
from src.j2_first_legal import map_proposal
from src.j2_bc_expert import EXPERT, RULE, PilotEnv, contract, expert_request
from src.j2_bc import load_actor
from src.j2_lane_effectiveness import evaluate_archives, rows, write
from src.j2_driving_behavior import topology_transitions
from src.j2_training import policy_action


def run(config, binary, output, route_sha, split, checkpoint=None):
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
        if actor is not None:
            return policy_action(actor, frame, "cpu", deterministic=True)
        obs = frame.observation.actor.tolist()
        accel, direction, valid = expert_request(env, frame)
        proposal = np.array([np.clip(accel, -5, 5), direction * 5], dtype=np.float32)
        mapped = map_proposal(frame, proposal)
        pending.update(episode_id=f"{split}-{seed}", seed=seed, step=frame.observation.active_step,
                       time=frame.observation.simulation_time, obs_actor=obs, raw_request=[accel, direction],
                       mapped_request=mapped.tolist(), bounds=list(frame.bounds), lateral_mask=frame.lateral_mask,
                       lateral_class=parse_action(mapped)[1] if valid else None, lon_valid=True, lat_valid=valid,
                       label_source=EXPERT)
        return mapped

    def feedback(frame, result, record):
        nonlocal discounted
        # Include every simulator tick, including a terminal tick without a submitted action.
        discounted += .999 ** frame.observation.active_step * result.reward
        if not result.advanced:
            return
        trace = result.info["control_trace"]
        if trace["road"] == "E75":
            e75_speeds.append(trace["speed_mps"])
        counts["limited_accel_steps"] += abs(trace["commanded_acceleration_mps2"] - trace["requested_acceleration_mps2"]) > 1e-5
        counts["following_brake_steps"] += bool(trace["leader_id"] is not None and result.action[0] < 0)
        counts["free_steps"] += trace["leader_id"] is None
        if actor is None:
            samples.append(dict(pending, feedback=dict(trace=trace, intent=record["intent"], events=record["events"],
                                                       time=result.info["simulation_time"])))

    try:
        log, steps = rollout(env, output, decide, feedback)
        summary = log.summary(env, 1, steps)
        runtime = dict(env.j2_world.runtime)
    finally:
        env.close()
    folder, = (output / "driving").glob("episode-*")
    events = rows(folder, "events")
    connections = topology_transitions(rows(folder, "trajectory"))
    evaluate_archives(output / "effectiveness", episode_roots=(output / "driving",))
    summary.update(controller=actor.variant if actor else EXPERT, split=split, seed=seed, runtime=runtime,
                   bc_contract=contract(), expert=RULE if actor is None else None,
                   checkpoint_sha256=sha256(checkpoint) if actor else None,
                   discounted_return=discounted, gamma=.999, diagnostics=dict(counts),
                   e75_steps=len(e75_speeds), e75_speed_sum=sum(e75_speeds),
                   connections=len(connections), exited_e75=any(x["source"].startswith("E75_") for x in connections),
                   completed_events=sum(e["event_status"] == "completed" and not e["unknown_reason"] for e in events),
                   overtakes=sum(bool(m["passed"]) for m in rows(folder, "maneuvers")))
    if actor is None:
        with gzip.open(output / "samples.jsonl.gz", "wt") as stream:
            for row in samples:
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
    a = p.parse_args()
    torch.set_num_threads(1)
    run(a.config, a.sumo_binary, a.output, a.route_sha256, a.split, a.checkpoint)


if __name__ == "__main__":
    main()
