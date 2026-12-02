"""Run the paired J2 DAgger-4 / Scratch study on a frozen remote snapshot."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import gzip
import json
from multiprocessing import get_context
from pathlib import Path
from random import SystemRandom
import shutil
from statistics import mean

import torch

from src.envs.j2_common import EGO_ROUTE, FROZEN_NET
from src.envs.route_lane_plan import RouteLaneNetwork
from src.experiment_tracking import sha256
from src.j2_bc_cases import generate_case
from src.j2_bc_closed_loop import episode_metrics
from src.j2_bc_expert import PilotEnv
from src.j2_bc_rollout import run as actor_rollout
from src.j2_checkpoint import read_checkpoint
from src.j2_dagger_metrics import recovery_events
from src.j2_implicit_reward import SplitDistance
from src.j2_native_evaluate import evaluate as native_rollout
from src.j2_training import main as train


NODES = (0, 10_000, 20_000, 50_000, 100_000)
SPLITS = {
    "fixed": range(22001, 22051),
    "prior": range(49001, 49021),
    "known_65ef0e": range(52201, 52221),
}
BASELINES = ("SUMO-Native", "SUMO-Strategic", "Rule-V2")
MODELS = ("DAgger-SAC", "SAC-Scratch")
SOURCE_ACTOR_SHA = "ab518a0b17034cdc3031cbb20a66fdb5ea7c26e56fc59fe71252ef3cb1654b2a"
TRAIN_ROUTE_SHA = "db24047f487ceb752d5dbe36e158d849bf3743994906b424d11eb89ad94b07de"
SUM_FIELDS = ("active_merges", "settled_crossings", "risk_steps", "critical_response", "accelerated",
              "request_risk_steps", "risk_request_accelerated", "risk_request_braked", "ramp_low_steps",
              "recovery_opportunities", "recoveries", "lateral_decisions", "illegal_before", "illegal_after",
              "requested", "submitted", "rejected", "deduplicated", "overwritten", "completed_events")


class StopTraining(RuntimeError):
    """The checkpoint exists and a predefined evaluation gate stopped training."""


def read(path):
    return json.loads(path.read_text())


def save(path, data):
    temp = path.with_suffix(path.suffix + ".new")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def initialize_worker():
    global GEOMETRY
    torch.set_num_threads(1)
    network = RouteLaneNetwork(FROZEN_NET)
    GEOMETRY = SplitDistance(network, network.plan(EGO_ROUTE, "passenger"))


def evaluate_episode(job):
    case, binary, root, arm, step, checkpoint, sampled = job
    seed, cfg, route = case["seed"], Path(case["config"]), case["route"]
    sample_seed = 600_000 + seed if sampled else None
    mode = "sampled" if sampled else "mean"
    path = root / case["split"] / arm / str(step) / mode / str(seed)
    if arm.startswith("SUMO-"):
        index = {"files": {str(seed): {"config_sha256": case["config_sha256"], "route_sha256": route}}}
        native_rollout(None, binary, path, seed, arm.removeprefix("SUMO-"), index, config=cfg, score_c5cc6f=True)
        trajectory = path / "trajectory.jsonl.gz"
    else:
        actor_rollout(cfg, binary, path, route, "eval", checkpoint, expert="v2",
                      sample_seed=sample_seed, policy_stats=True)
        trajectory, = (path / "driving").glob("episode-*/trajectory.jsonl.gz")
    summary = read(path / "summary.json")
    metrics = episode_metrics(path, GEOMETRY)
    limits = {"SUMO-Native": [31, 1621], "SUMO-Strategic": [31, 513]}
    expected_checkpoint = sha256(checkpoint) if checkpoint else None
    if (metrics["seed"] != seed or metrics["config"] != case["config_sha256"] or metrics["route"] != route
            or summary["runtime"]["net_sha256"] != case["net_sha256"]
            or summary["runtime"]["binary_sha256"] != case["binary_sha256"]
            or metrics["mode"] != limits.get(arm, [32, 0])
            or summary.get("checkpoint_sha256") != expected_checkpoint or summary.get("sample_seed") != sample_seed
            or metrics["return_bound"] != 0. or metrics["illegal_after"]):
        raise ValueError(f"Evaluation contract mismatch for {path}")
    with gzip.open(trajectory, "rt") as stream:
        frames = [json.loads(line) for line in stream]
    recoveries, _ = recovery_events(frames)
    ramp = [frame["ego"]["speed_mps"] for frame in frames
            if frame["ego"] and frame["ego"]["lane_id"] == "E75_0"]
    first_cross_speed = next((pre["ego"]["speed_mps"] for pre, post in zip(frames, frames[1:])
                              if pre["ego"] and post["ego"] and not post["teleports"]
                              and pre["ego"]["lane_id"] == "E75_0" and post["ego"]["lane_id"] == "E75_1"), None)
    request_metrics = Counter()
    if trajectory.parent != path:
        with (path / "steps.jsonl").open() as stream:
            for row in map(json.loads, stream):
                inputs = row.get("implicit_reward_state")
                if (row["effective_action"] is not None and inputs
                        and inputs["front"]["ttc_s"] is not None and inputs["front"]["ttc_s"] < 3.):
                    action = row["effective_action"][0]
                    request_metrics.update(request_risk_steps=1, risk_request_accelerated=action > 0.,
                                           risk_request_braked=action <= -2.)
    return dict(**metrics, arm=arm, step=step, sampling=mode, sample_seed=sample_seed, split=case["split"],
                path=str(path), checkpoint_sha256=expected_checkpoint, first_cross_speed=first_cross_speed,
                ramp_low_steps=sum(speed < 1. for speed in ramp), ramp_mean_speed=mean(ramp) if ramp else None,
                recovery_opportunities=len(recoveries), recoveries=sum(event["success"] for event in recoveries),
                completed_events=summary.get("completed_events"), **(metrics["requests"] or {}),
                **{key: request_metrics[key] if trajectory.parent != path else None for key in
                   ("request_risk_steps", "risk_request_accelerated", "risk_request_braked")},
                action_distribution=summary.get("action_distribution"), latent_std=summary.get("latent_std"))


def aggregate(rows):
    outcomes = Counter(row["reason"] for row in rows)
    arrivals = [row["duration"] for row in rows if row["reason"] == "Arrived"]
    crossing = [row["first_cross_speed"] for row in rows if row["first_cross_speed"] is not None]
    result = dict(n=len(rows), outcomes=dict(outcomes), arrivals=outcomes["Arrived"], collisions=outcomes["Collision"],
                  stalls=outcomes["Stalled"], missed_exit=outcomes["Missed Exit"], mean_speed=mean(row["mean_speed"] for row in rows),
                  mean_arrival_s=mean(arrivals) if arrivals else None, mean_e75_s=mean(row["e75"] for row in rows),
                  mean_cross_speed=mean(crossing) if crossing else None, cross_speed_n=len(crossing),
                  mean_return=mean(row["discounted"] for row in rows))
    for key in SUM_FIELDS:
        values = [row[key] for row in rows if row.get(key) is not None]
        result[key] = sum(values) if values else None
    return result


def case_record(args, folder, seed, split, previous=None):
    template = args.traffic / "inputs" / "medium" / "44002" / "episode.sumocfg"
    if split == "fixed":
        config = args.traffic / "inputs" / "medium" / str(seed) / "episode.sumocfg"
        route = sha256(config.with_name("ego.rou.xml"))
        if sha256(config) != previous["config"]:
            raise ValueError(f"Fixed case {seed} config changed")
    else:
        config, route = generate_case(folder / str(seed), seed, "Medium", template, TRAIN_ROUTE_SHA)
    if route == TRAIN_ROUTE_SHA or (previous and route != previous["route"]):
        raise ValueError(f"Training overlap or archived route mismatch for {seed}")
    return dict(seed=seed, split=split, config=str(config), route=route, config_sha256=sha256(config),
                historical_config_sha256=previous["config"] if previous else None,
                net_sha256=sha256(FROZEN_NET), binary_sha256=sha256(args.sumo_binary))


def checkpoint_score(rows):
    primary = [row for row in rows if row["split"] in ("fixed", "prior") and row["sampling"] == "mean"]
    stats = aggregate(primary)
    return (-stats["arrivals"], stats["collisions"], stats["stalls"], -stats["mean_return"])


def select(results, completed):
    selection = {}
    for arm in MODELS:
        candidates = {step: rows for (name, step), rows in results.items() if name == arm}
        if not candidates:
            raise ValueError(f"Missing evaluation candidates for {arm}")
        best = min(candidates, key=lambda step: (checkpoint_score(candidates[step]), step))
        selection[arm] = dict(step=best, completed=completed[arm], score=checkpoint_score(candidates[best]))
    return selection


def write_csv(path, rows):
    keys = sorted(set().union(*(row.keys() for row in rows)))
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows({key: json.dumps(value, ensure_ascii=False) if isinstance(value, (list, dict)) else value
                          for key, value in row.items()} for row in rows)


def write_training_curve(folder):
    with (folder / "updates.jsonl").open() as stream:
        bins = defaultdict(lambda: defaultdict(list))
        for row in map(json.loads, stream):
            phase = row["phase"]
            axis = row["critic_warmup_update"] if phase == "critic_warmup" else row["transition"]
            width = 200 if phase == "critic_warmup" else 1000
            bucket = bins[phase, ((axis - 1) // width + 1) * width]
            for key in ("actor_loss", "alpha", "alpha_loss", "q1_loss", "q2_loss", "q1_mean", "q2_mean",
                        "target_mean", "td_abs_mean", "td_abs_max", "lon_entropy", "lat_entropy",
                        "lateral_batch_count", "critic_grad_norm", "actor_grad_norm", "replay_lateral_fraction"):
                if row.get(key) is not None:
                    bucket[key].append(row[key])
    rows = [dict(phase=phase, bin_end=end, updates=len(metrics["q1_loss"]),
                 **{key: max(values) if key == "td_abs_max" else mean(values) for key, values in metrics.items()})
            for (phase, end), metrics in bins.items()]
    if rows:
        write_csv(folder / "training-curve.csv", rows)


def write_paired_results(path, results, final):
    frozen = results["DAgger-SAC", 0]
    rows = []
    comparisons = [(f"{name}-{step}", arm_rows, "DAgger-Frozen", frozen)
                   for (name, step), arm_rows in results.items() if name in MODELS and step]
    comparisons += [(f"DAgger-SAC-{step}", results["DAgger-SAC", step],
                     f"SAC-Scratch-{step}", results["SAC-Scratch", step])
                    for step in NODES if ("DAgger-SAC", step) in results and ("SAC-Scratch", step) in results]
    comparisons += [(name, final[name], "DAgger-Frozen", final["DAgger-Frozen"])
                    for name in (*BASELINES, *MODELS)]
    comparisons += [("DAgger-SAC", final["DAgger-SAC"], "SAC-Scratch", final["SAC-Scratch"])]
    for left, samples, right, reference in comparisons:
        right_by_case = {(r["seed"], r["split"], r["sampling"]): r for r in reference}
        for split, sampling in sorted({(row["split"], row["sampling"]) for row in samples}):
            pairs = [(r, right_by_case[r["seed"], split, sampling]) for r in samples
                     if r["split"] == split and r["sampling"] == sampling and (r["seed"], split, sampling) in right_by_case]
            if not pairs:
                continue
            joint = [(a, b) for a, b in pairs if a["reason"] == b["reason"] == "Arrived"]
            rows.append(dict(left=left, right=right, split=split, sampling=sampling, n=len(pairs),
                             arrivals_only_left=sum(a["reason"] == "Arrived" != b["reason"] for a, b in pairs),
                             arrivals_only_right=sum(b["reason"] == "Arrived" != a["reason"] for a, b in pairs),
                             mean_return_difference=mean(a["discounted"] - b["discounted"] for a, b in pairs),
                             common_arrivals=len(joint),
                             common_arrival_time_difference=mean(a["duration"] - b["duration"] for a, b in joint) if joint else None))
    write_csv(path, rows)


def run(args):
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    if sha256(args.actor) != SOURCE_ACTOR_SHA or shutil.disk_usage(args.output).free < 30 * 1024**3:
        raise ValueError("Expected DAgger-4 export and at least 30 GiB free for Replay and evaluation traces")
    train_config = args.traffic / "inputs" / "medium" / "44002" / "episode.sumocfg"
    if sha256(train_config.with_name("ego.rou.xml")) != TRAIN_ROUTE_SHA:
        raise ValueError("Expected archived Medium-44002 training route")
    archive = {row["seed"]: row for row in read(args.development_reference)}
    if len(archive) != 90 or set(archive) != set().union(*SPLITS.values()):
        raise ValueError("Expected the exact fixed 50, original 20 and known 65ef0e 20")
    metadata = read_checkpoint(args.actor)
    exclude_seeds = set(metadata["fit_seeds"]) | set(archive)
    exclude_routes = set(metadata["fit_routes"])
    development = [case_record(args, args.output / "inputs" / split, seed, split, archive[seed])
                   for split, seeds in SPLITS.items() for seed in seeds]
    if exclude_routes.intersection(case["route"] for case in development):
        raise ValueError("Archived case overlaps Actor fitting")
    save(args.output / "development.json", development)
    results = {}
    completed = {}
    with (ProcessPoolExecutor(max_workers=args.eval_workers, mp_context=get_context("spawn"),
                              initializer=initialize_worker) as pool,
          (args.output / "metrics.jsonl").open("x") as progress):
        def log(**row):
            progress.write(json.dumps(row, allow_nan=False) + "\n")
            progress.flush()

        def batch(cases, name, step, checkpoint=None):
            jobs = [(case, args.sumo_binary, args.output / "evaluation", name, step, checkpoint, sampled)
                    for sampled in ((False, True) if checkpoint else (False,)) for case in cases]
            rows = []
            for row in pool.map(evaluate_episode, jobs):
                log(event="evaluation_episode", **row)
                rows.append(row)
            for split in sorted({row["split"] for row in rows}):
                for mode in sorted({row["sampling"] for row in rows}):
                    summary = aggregate([r for r in rows if r["sampling"] == mode and r["split"] == split])
                    log(event="evaluation_summary", arm=name, step=step, sampling=mode, split=split, **summary)
            return rows

        severe = 0
        for arm in MODELS:
            def on_checkpoint(step, path):
                nonlocal severe
                if step not in NODES:
                    return
                log(event="checkpoint", arm=arm, step=step, path=str(path), sha256=sha256(path))
                results[arm, step] = rows = batch(development, arm, step, path)
                if arm != "DAgger-SAC":
                    return
                if step == 0:
                    mismatches = [r["seed"] for r in rows if r["sampling"] == "mean"
                                  and r["reason"] != archive[r["seed"]]["reason"]]
                    log(event="zero_step_archive_check", mismatched_outcomes=mismatches, cases=90)
                    if mismatches:
                        raise StopTraining("Zero-step archival termination results differ")
                else:
                    baseline = checkpoint_score(results[arm, 0])
                    current = checkpoint_score(rows)
                    arrival_drop = current[0] - baseline[0]
                    collision_increase = current[1] - baseline[1]
                    severe = severe + 1 if arrival_drop >= 11 and collision_increase >= 7 else 0
                    log(event="degradation_gate", arm=arm, step=step, repeated=severe,
                        arrival_drop=arrival_drop, collision_increase=collision_increase)
                    if step < NODES[-1] and (severe >= 2 or collision_increase >= 18):
                        raise StopTraining("Sustained degradation or large collision increase")

            save_dir = args.output / arm
            argv = ["train", "--variant", "A", "--device", args.device, "--torch-threads", "1", "--critic-mode", "live",
                    "--seed", "42", "--steps", "100000", "--checkpoint-every", "10000",
                    "--legal-actions", "--reward-version", PilotEnv.reward_version, "--gamma", ".999",
                    "--learning-rate", "0.00003", "--initial-alpha", "0.01", "--tau", "0.005",
                    "--train-every", "1", "--batch-size", "512", "--replay-capacity", "1000000",
                    "--learning-starts", "5000", "--prefill-steps", "5000", "--prefill-policy", "sampled",
                    "--critic-warmup-updates", "2000", "--config", str(train_config),
                    "--route-sha256", TRAIN_ROUTE_SHA, "--output", str(save_dir),
                    "--sumo-binary", str(args.sumo_binary), "--source-manifest", str(args.source_manifest)]
            if arm == "DAgger-SAC":
                argv += ["--actor-init", str(args.actor)]
            log(event="training_command", arm=arm, argv=argv)
            try:
                train(argv, checkpoint_callback=on_checkpoint)
            except StopTraining as exc:
                log(event="training_paused", arm=arm, reason=str(exc))
                if not (save_dir / "step-10000.pt").exists():
                    raise
                completed[arm] = False
            else:
                completed[arm] = True
                log(event="training_completed", arm=arm, progress=read(save_dir / "summary.json"))
            finally:
                if (save_dir / "updates.jsonl").is_file():
                    write_training_curve(save_dir)

        for name in BASELINES:
            results[name, 0] = batch(development, name, 0)
        selection = select(results, completed)
        save(args.output / "selected.json", selection)
        final_seeds = (read(args.final_seeds) if args.final_seeds else
                       sorted(SystemRandom().sample(range(700000, 900000), 20)))
        if (len(final_seeds) != len(set(final_seeds)) or len(final_seeds) != 20
                or not all(type(seed) is int and 700000 <= seed < 900000 for seed in final_seeds)
                or exclude_seeds.intersection(final_seeds)):
            raise ValueError("Final seed manifest overlaps earlier cases or has an invalid size or namespace")
        save(args.output / "final-seeds.json", final_seeds)
        test = [case_record(args, args.output / "inputs" / "final", seed, "final") for seed in final_seeds]
        if (exclude_routes | {case["route"] for case in development}).intersection(case["route"] for case in test):
            raise ValueError("Final route overlaps earlier cases")
        save(args.output / "final-inputs.json", test)
        final = {name: batch(test, name, 0) for name in BASELINES}
        final["DAgger-Frozen"] = batch(test, "DAgger-Frozen", 0, args.output / "DAgger-SAC" / "step-0.pt")
        for arm, saved in selection.items():
            step = saved["step"]
            final[arm] = batch(test, arm, step, args.output / arm / f"step-{step}.pt")
    rows = [r for group in [*results.values(), *final.values()] for r in group]
    write_csv(args.output / "episodes.csv", rows)
    write_paired_results(args.output / "paired.csv", results, final)
    save(args.output / "complete.json", dict(selection=selection, evaluation_rows=len(rows)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("output", "traffic", "sumo-binary", "actor", "development-reference", "source-manifest"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--eval-workers", type=int, default=8)
    p.add_argument("--final-seeds", type=Path, help="Replay the seed manifest from a completed experiment")
    args = p.parse_args()
    for key, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, key, value.resolve())
    run(args)


if __name__ == "__main__":
    main()
