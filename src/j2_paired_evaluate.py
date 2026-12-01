"""Evaluate one A/B checkpoint pair against a fixed list of J2 traffic inputs."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from statistics import mean
from xml.etree import ElementTree

import torch

from src.experiment_tracking import atomic_json, sha256
from src.j2_first_evaluation import summarize
from src.j2_checkpoint import read_checkpoint, validate_weights
from src.j2_effectiveness_evaluate import run as evaluate
from src.envs.j2_common import FROZEN, WARMUP


def load_cases(manifest):
    cases = json.loads(manifest.read_text())
    if not isinstance(cases, list) or not cases:
        raise ValueError("Expected a nonempty JSON array of cases")
    seen = set()
    for case in cases:
        config = (manifest.parent / case["config"]).resolve()
        tree = ElementTree.parse(config)
        route = config.parent / tree.find("input/route-files").attrib["value"]
        seed = int(tree.find("random_number/seed").attrib["value"])
        digest = sha256(route)
        key = (digest, seed)
        tier = case["tier"]
        if tier not in WARMUP or (config.parent.parent == FROZEN and config.parent.name != tier):
            raise ValueError(f"Invalid tier for {config}")
        if (digest != case["input_route_sha256"] or type(case["seed"]) is not int
                or seed != case["seed"] or key in seen):
            raise ValueError(f"Duplicate or mismatched traffic input: {config}")
        seen.add(key)
        case.update(config=str(config), config_sha256=sha256(config))
    return cases


def sample_row(case, result, metrics, output):
    events = metrics["episodes"]["effective_lane_changes"]
    safety = metrics["episodes"]["safety"]
    counts = result["counts"]
    return dict(tier=case["tier"], seed=result["evaluation_seed"], input_route_sha256=case["input_route_sha256"],
                variant=result["variant"], training_seed=result["training_seed"], training_steps=result["training_steps"],
                checkpoint_sha256=result["checkpoint_sha256"], reward_version=result["evaluation_reward_version"],
                terminal=result["terminal_reason"], steps=result["episode_steps"], mean_speed_mps=result["mean_speed_mps"],
                emergency_stop=safety["observed_emergency_stops"],
                min_same_lane_ttc_s=safety["min_same_lane_ttc_s"]["minimum"],
                travel_time_s=result["travel_time_s"], requested=counts.get("requested", 0),
                submitted=counts.get("submitted", 0), completed=events["completed"], evaluable=events["evaluable"],
                effective=events["effective"], effectiveness_version=metrics["version"],
                summary=str(output / "summary.json"))


def group_row(rows):
    full = [r for r in rows if r["terminal"] != "Budget Cutoff"]
    reasons = Counter(r["terminal"] for r in full)
    arrived = [r["travel_time_s"] for r in full if r["terminal"] == "Arrived"]
    ttc = [r["min_same_lane_ttc_s"] for r in full if r["min_same_lane_ttc_s"] is not None]
    n = len(full)
    evaluable = sum(r["evaluable"] for r in full)
    effective = sum(r["effective"] for r in full)
    return dict(tier=rows[0]["tier"], variant=rows[0]["variant"], training_seed=rows[0]["training_seed"],
                training_seed_n=1, training_steps=rows[0]["training_steps"], checkpoint_sha256=rows[0]["checkpoint_sha256"],
                reward_version=rows[0]["reward_version"], eval_n=len(rows), complete_n=n, cutoff_n=len(rows)-n,
                arrived_n=len(arrived), collision_n=reasons["Collision"], missed_exit_n=reasons["Missed Exit"],
                timeout_n=reasons["Timeout"], other_terminal_n=n-sum(reasons[k] for k in
                ("Arrived", "Collision", "Missed Exit", "Timeout")), arrival_rate=len(arrived)/n if n else None,
                collision_rate=reasons["Collision"]/n if n else None,
                missed_exit_rate=reasons["Missed Exit"]/n if n else None,
                emergency_stop_n=sum(r["emergency_stop"] for r in full),
                ttc_observed_episode_n=len(ttc), mean_episode_min_same_lane_ttc_s=mean(ttc) if ttc else None,
                mean_episode_speed_mps=mean(r["mean_speed_mps"] for r in full) if full else None,
                arrived_mean_travel_time_s=mean(arrived) if arrived else None,
                requested=sum(r["requested"] for r in full), submitted=sum(r["submitted"] for r in full),
                completed=sum(r["completed"] for r in full), evaluable=evaluable, effective=effective,
                effective_rate=effective/evaluable if evaluable else None,
                effectiveness_version=rows[0]["effectiveness_version"])


def common_arrivals(rows):
    pairs = {}
    for row in rows:
        pairs.setdefault((row["tier"], row["seed"]), {})[row["variant"]] = row
    result = {}
    for tier in dict.fromkeys(row["tier"] for row in rows):
        matched = []
        for (group, seed), pair in pairs.items():
            if group != tier or any(pair[v]["terminal"] != "Arrived" for v in ("A", "B")):
                continue
            matched.append({"seed": seed, **{
                metric: pair["B"][metric] - pair["A"][metric]
                for metric in ("mean_speed_mps", "travel_time_s")
            }})
        result[tier] = {"count": len(matched), "per_seed_B_minus_A": matched,
                        "mean_B_minus_A": {k: mean(r[k] for r in matched) if matched else None
                                           for k in ("mean_speed_mps", "travel_time_s")}}
    return result


def write_csv(path, rows):
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        for row in rows:
            writer.writerow({k: "N/A" if v is None and k.endswith("_rate") else v for k, v in row.items()})


def run(args):
    cases = load_cases(args.cases)
    models = {}
    for variant, path in (("A", args.checkpoint_a), ("B", args.checkpoint_b)):
        state = read_checkpoint(path)
        validate_weights(state, variant)
        models[variant] = dict(path=str(path.resolve()), sha256=sha256(path),
                               seed=state.get("train_seed"), steps=state["progress"]["steps"])
        del state
    if models["A"]["seed"] is None or any(models["A"][k] != models["B"][k] for k in ("seed", "steps")):
        raise ValueError("Paired checkpoints must have the same known training seed and step count")
    args.output.mkdir(parents=True, exist_ok=False)
    atomic_json(args.output / "manifest.json", dict(cases=cases, checkpoints=models, cases_sha256=sha256(args.cases)))
    samples = []
    evaluation_source = None
    for index, case in enumerate(cases, 1):
        previous = None
        for variant, model in models.items():
            dest = args.output / f"case-{index:04d}" / variant
            result, metrics = evaluate(argparse.Namespace(config=Path(case["config"]), output=dest,
                sumo_binary=args.sumo_binary, checkpoint=Path(model["path"]), variant=variant, device=args.device,
                source_manifest=args.source_manifest, route_sha256=case["input_route_sha256"],
                legal_actions=getattr(args, "legal_actions", None),
                counterfactual=getattr(args, "counterfactual", False),
                counterfactual_limit=getattr(args, "counterfactual_limit", None)))
            if evaluation_source is not None and result["evaluation_source"] != evaluation_source:
                raise ValueError("Evaluation source changed during the paired run")
            evaluation_source = result["evaluation_source"]
            runtime = result["runtime"]
            if (result["checkpoint_sha256"] != model["sha256"] or runtime["config_sha256"] != case["config_sha256"]
                    or runtime["input_route_sha256"] != case["input_route_sha256"] or runtime["seed"] != case["seed"]):
                raise ValueError("Runtime inputs differ from the pinned manifest")
            conditions = [runtime[k] for k in ("route_sha256", "net_sha256", "binary_sha256")]
            conditions.extend(result[k] for k in ("evaluation_max_active_steps", "evaluation_reward_version",
                              "evaluation_reward_parameters", "evaluation_termination_version"))
            conditions.append(result.get("evaluation_legal_actions"))
            if previous is not None and previous != conditions:
                raise ValueError("A/B evaluation conditions differ")
            previous = conditions
            samples.append(sample_row(case, result, metrics, dest))
    groups = [group_row([r for r in samples if r["tier"] == tier and r["variant"] == variant])
              for tier in dict.fromkeys(c["tier"] for c in cases) for variant in models]
    for group in groups:
        selected = [r for r in samples if r["variant"] == group["variant"] and r["tier"] == group["tier"]]
        reports = [json.loads((Path(r["summary"]).parent / "first" / "report.json").read_text()) for r in selected]
        totals = summarize([event for r in reports for event in r["events"]],
                           [passage for r in reports for passage in r["transitions"]],
                           [attempt for r in reports for attempt in r["attempts"]],
                           sum(r["summary"]["requested"] for r in reports),
                           sum(r["summary"]["submitted"] for r in reports))
        atomic_json(args.output / f"first-{group['tier']}-{group['variant']}.json", totals)
    atomic_json(args.output / "common-arrivals.json", common_arrivals(samples))
    write_csv(args.output / "samples.csv", samples)
    write_csv(args.output / "summary.csv", groups)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("checkpoint-a", "checkpoint-b", "cases", "sumo-binary", "output"):
        parser.add_argument("--" + option, type=Path, required=True)
    parser.add_argument("--legal-actions", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--counterfactual", action="store_true")
    parser.add_argument("--counterfactual-limit", type=int, help="Maximum new pairs per policy per episode")
    parser.add_argument("--source-manifest", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--torch-threads", type=int)
    args = parser.parse_args()
    if args.torch_threads is not None:
        torch.set_num_threads(args.torch_threads)
    run(args)
