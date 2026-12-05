"""Evaluate a frozen J2 A/B actor and publish offline driving metrics."""

import argparse
from math import isfinite
from pathlib import Path

import torch

from src.envs.j2_driving_evaluation import DrivingEvaluation, DrivingRecorder
from src.envs.j2_learning import J2Collector
from src.j2_driving_behavior import location
from src.j2_implicit_reward import SplitDistance
from src.j2_checkpoint import read_checkpoint
from src.j2_first_evaluation import evaluate_episode
from src.j2_lane_effectiveness import evaluate_archives, write
from src.agents.j2_policy import POLICY_WIDTHS
from src.j2_hybrid import HybridCollector
from src.j2_training import (
    EpisodeLog, evaluation_record, _append_json, _make_env, _policy_from_checkpoint, _resolve_reward, policy_action,
)


class EffectivenessRecorder(DrivingRecorder):
    """Sample optional native timeLoss before the environment removes Ego."""

    @staticmethod
    def add_time_loss(env, frame):
        if frame["ego"] is not None:
            value = env.world.conn.vehicle.getTimeLoss("ego")
            frame["ego"]["time_loss_s"] = value if isfinite(value) and value >= 0 else None

    def __init__(self, config, env):
        self.split_distance = SplitDistance(env.lane_network, env.route_lane_plans["ego"])
        super().__init__(config, env)
        self.add_time_loss(env, self.frames[0])

    def _append(self, frame, env, updates):
        ego = frame["ego"]
        if ego:
            key = ego["route_index"], ego["lane_id"]
            distance = (self.split_distance.remaining(*key, ego["lane_position_m"])
                        if key in self.split_distance.start else None)
            ego.update(location(ego, distance))
        super()._append(frame, env, updates)

    def finish(self, reason, time=None):
        if not self.frames:
            return
        for event in self.events.values():
            owner = next(link["request_id"] for link in event["request_links"] if link["relation"] == "physical_owner")
            event["decision"] = location(self.frames[self.requests[owner]["decision_frame"]]["ego"])
            event["stage"] = event["decision"]["stage"]
            event["onset"] = location(self.frames[event["first_frame"]]["ego"])
            event["completion"] = (location(self.frames[event["last_frame"]]["ego"])
                                   if event["event_status"] == "completed" and not event["unknown_reason"] else None)
        super().finish(reason, time)

    def after_simulation(self, env, collisions, arrivals, emergency_stops):
        super().after_simulation(env, collisions, arrivals, emergency_stops)
        self.add_time_loss(env, self.post)


def run(args):
    checkpoint = read_checkpoint(args.checkpoint)
    _resolve_reward(args, checkpoint)
    actor, progress = _policy_from_checkpoint(checkpoint, args.device, args.variant)
    args.output.mkdir(parents=True, exist_ok=False)
    env = _make_env(args, driving_evaluation=DrivingEvaluation(args.output / "driving"))
    collector = (HybridCollector if args.hybrid else J2Collector)(env)
    log = EpisodeLog()
    steps = 0
    try:
        record = evaluation_record(args, checkpoint, env)
        collector.reset()
        env._driving_recorder = EffectivenessRecorder(env.driving_evaluation, env)
        with (args.output / "steps.jsonl").open("w", encoding="utf-8") as stream:
            while True:
                frame = env.decision_frame()
                result = collector.step(frame, policy_action(actor, frame, args.device, deterministic=True))
                steps += result.advanced
                _append_json(stream, log.record(result, frame, 1, steps))
                if result.done:
                    break
        summary = dict(**record, variant=actor.variant, checkpoint=str(args.checkpoint.resolve()), progress=progress,
                       runtime=env.j2_world.runtime, **log.summary(env, 1, steps))
        if hasattr(env, "reward_parameters"):
            summary["sac"] = checkpoint.get("sac")
        write(args.output / "summary.json", summary)
    finally:
        env.close()
    first = evaluate_episode(args.output, args.output / "first",
                             execute=getattr(args, "counterfactual", False),
                             limit=getattr(args, "counterfactual_limit", None), binary=args.sumo_binary)
    if args.hybrid:
        report = first["summary"]
        summary["strict_effectiveness"] = dict(
            confirmed=report["effective"] if report["evaluable"] else None, evaluable=report["evaluable"],
            completed=report["completed"], status="paired" if report["evaluable"] else "no_evaluable_pair",
        )
        write(args.output / "summary.json", summary)
    metrics = evaluate_archives(args.output / "effectiveness", episode_roots=(args.output / "driving",),
                                pair_roots=(args.output / "first" / "pairs",))
    metrics["episodes"]["effective_lane_changes"] = first["summary"]
    metrics["first_report"] = "first/report.json"
    metrics["counterfactual"] = first["attempts"]
    write(args.output / "effectiveness" / "summary.json", metrics)
    print(f"J2 {actor.variant} effectiveness | {summary['terminal_reason']} | steps={steps}", flush=True)

    return summary, metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("config", "sumo-binary", "checkpoint", "output"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    parser.add_argument("--route-sha256")
    parser.add_argument("--source-manifest", type=Path)
    parser.add_argument("--variant", choices=POLICY_WIDTHS)
    parser.add_argument("--legal-actions", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--counterfactual", action="store_true", help="Replay eligible observed LC decisions")
    parser.add_argument("--counterfactual-limit", type=int, help="Maximum new pairs per episode")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--torch-threads", type=int)
    args = parser.parse_args()
    if args.torch_threads is not None:
        torch.set_num_threads(args.torch_threads)
    run(args)


if __name__ == "__main__":
    main()
