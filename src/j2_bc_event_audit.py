"""Measure frozen Actor likelihoods at genuine expert decisions, on the natural episode distribution."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import torch

from src.agents.j2_policy import ACTION_SCALE
from src.j2_bc import distribution_parameters, load_actor, outputs, read_episode
from src.j2_bc_events import decision_groups


@torch.inference_mode()
def audit(actor, paths, split):
    by_road, strata = defaultdict(Counter), defaultdict(list)
    requests, physical = defaultdict(set), defaultdict(set)
    event_rows = []
    ramp_speed = defaultdict(Counter)
    for path in paths:
        meta, records = read_episode(path, split, "v2")
        groups = decision_groups(records)
        ramp = [r for r in records if r["feedback"]["trace"]["road"] == "E75" and r["obs_actor"][1] == 0]
        if ramp:
            ramp_obs = torch.tensor([r["obs_actor"] for r in ramp], dtype=torch.float32)
            mu_lon, _, _ = distribution_parameters(actor, ramp_obs)
            acc = (ACTION_SCALE * mu_lon.tanh()).tolist()
            for row, a in zip(ramp, acc):
                v = row["obs_actor"][2]
                speed_bin = "<1" if v < 1. else "1-5" if v < 5. else ">=5"
                teacher = row["mapped_request"][0]
                ramp_speed[speed_bin].update(n=1, student=a, teacher=teacher,
                    teacher_accel=int(teacher>=1), missed_accel=int(teacher>=1 and a<=0))
        batch = [r for r in records if r["lat_valid"]]
        obs = torch.tensor([r["obs_actor"] for r in batch], dtype=torch.float32)
        bounds = torch.tensor([r["bounds"] for r in batch], dtype=torch.float32)
        _, mu, std = distribution_parameters(actor, obs)
        raw_bounds = obs.new_tensor([-5., 5.]).expand_as(bounds)
        _, probs, raw_class = outputs(actor, obs, raw_bounds)
        _, _, mapped = outputs(actor, obs, bounds)
        actions = ACTION_SCALE * mu.tanh()
        previous = None
        for i, row in enumerate(batch):
            direction, step = row["lateral_class"], row["step"]
            road = row["feedback"]["trace"]["road"]
            lane = int(row["obs_actor"][1])
            key = f"{road}/{direction}"
            by_road[road][direction] += 1
            intent = row["feedback"]["intent"]
            if intent["request_id"] and intent["disposition"] == "submitted":
                requests[key].add((meta["seed"], intent["request_id"]))
            kind = groups[step][0] if groups[step] else "unlinked_proposal"
            strata[kind].append(float(probs[i, 2]))
            if direction:
                j = direction + 1
                prev_p = None
                if previous is not None and previous[:3] == (road, lane, step-5):
                    prev_p = previous[3][j]
                event_rows.append(dict(seed=meta["seed"], step=step, road=road, lane=lane, direction=direction,
                    request_id=intent["request_id"], disposition=intent["disposition"], age=row["obs_actor"][-6],
                    latent_mu=float(mu[i]), latent_sigma=float(std[i]), action=float(actions[i]),
                    margin=float(direction*actions[i]-ACTION_SCALE/3), probability=probs[i].tolist(),
                    raw=int(raw_class[i])-1, mapped=int(mapped[i])-1, previous_probability=prev_p))
            previous = road, lane, step, probs[i].tolist()
        for r in records:
            for e in r["feedback"]["events"]:
                if e["event"]=="completed" and e.get("event_id"):
                    physical[f"{e['road']}/{e['direction']}"].add((meta["seed"],e["event_id"]))
    return dict(ramp_speed=ramp_speed, by_road={k:dict(v) for k,v in by_road.items()}, requests={k:len(v) for k,v in requests.items()},
                completions={k:len(v) for k,v in physical.items()}, events=event_rows,
                strata={k:dict(n=len(v),mean_p_left=sum(v)/len(v)) for k,v in strata.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--episodes", type=Path, nargs="+", required=True)
    parser.add_argument("--split", choices=("train","val"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    actor, _ = load_actor(args.checkpoint)
    with args.output.open("x") as stream:
        json.dump(audit(actor, args.episodes, args.split), stream, allow_nan=False)
