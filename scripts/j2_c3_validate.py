"""Acquire an independent, seed-disjoint C3 counterfactual panel after checkpoint lock."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

from scripts import j2_c2_evaluate as c2
from scripts.j2_c3_recovery import extend
from scripts.j2_c3_train import ACTOR_SHA256, MODES, REPLAY_SHA
from scripts.j2_dagger_sac_study import TRAIN_ROUTE_SHA
from src.experiment_tracking import sha256
from src.j2_bc_cases import generate_case
from src.j2_checkpoint import read_checkpoint
from src.j2_sac_stages import actor_digest
from src.j2_bc import actor_from_state


def initialize(diagnostic, root, binary, original, actor):
    c2.initialize(diagnostic, root, binary, original)
    if actor_digest(c2.PROTOCOL.ACTORS[0]) != actor_digest(actor_from_state(read_checkpoint(actor))):
        raise ValueError("Branch continuation differs from frozen DAgger-4")


def inspect_case(job):
    root, binary, actor, case = job
    ref = c2.PROTOCOL
    terminal = [c2._factual((root, binary, actor, case, sampled)) for sampled in (False, True)]
    # Use C2's factual traffic predicates, scoped to one route so rare routes survive shortlisting.
    original = ref.cases
    ref.cases = lambda _: [case]
    try:
        jobs = ref.shortlist(root)
    finally:
        ref.cases = original
    states = []
    for _, policy, choices in jobs:
        folder = ref.episode(root, case["split"], case["seed"], policy)
        speed = [r["control"]["pre"]["speed"] for r in ref.rows(folder / "steps.jsonl")]
        filtered = []
        for i, category in choices:
            if category == "recovery" and not any(min(speed[j:j+10]) >= 5 for j in
                    range(i+1, min(len(speed)-9, i+91))):
                continue
            filtered.append((i, category))
        if filtered:
            states.extend(ref.scanned((case, policy, filtered, root / "states")))
    for row in states:
        if row["category"] in ("merge_wait", "merge_gap"):
            rule = row["rule"]
            row["eligible"] = rule["lateral_valid"] and rule["direction"] == int(row["category"] == "merge_gap")
        else:
            row["eligible"] = True
    return terminal, [r for r in states if r["eligible"]]


def choose(candidates, categories):
    available = defaultdict(list)
    for row in candidates:
        available[row["category"]].append(row)
    used = set()
    selected = []
    counts = Counter()
    # Rarest categories take first pick. Cycle through observation-age and history bins.
    def take(category, quota):
        bins = Counter()
        pool = available[category]
        def stratum(s):
            a = s["decision"]["actor"]
            return (int(a[133]) // 4, int(np.count_nonzero(a[93:133])) // 8)
        for _ in range(quota):
            options = [s for s in pool if s["case"]["seed"] not in used]
            if not options:
                break
            pick = min(options, key=lambda s: (bins[stratum(s)], s["id"]))
            bins[stratum(pick)] += 1
            used.add(pick["case"]["seed"])
            counts[category] += 1
            selected.append(pick)
    order = sorted(categories, key=lambda k: len({s["case"]["seed"] for s in available[k]}))
    for k in order:
        take(k, 10)
    while len(selected) < 80:
        previous = len(selected)
        for k in sorted(order, key=lambda k: counts[k]):
            take(k, 1)
            if len(selected) == 80:
                break
        if previous == len(selected):
            break
    if not 60 <= len(selected) <= 80:
        raise ValueError(f"Insufficient independent scenario coverage: {counts}")
    return selected


def run(args):
    root = args.output.resolve()
    selection = c2.read(args.selection)
    if set(selection) != set(MODES) or any(sha256(Path(v["path"])) != v["sha256"] for v in selection.values()):
        raise ValueError("Invalid development lock")
    root.mkdir(parents=True, exist_ok=False)
    c2.write(root / "locked-models.json", selection)
    for d in ("study", "states"):
        (root / d).mkdir()
    c2root = args.c2.resolve()
    original = args.original.resolve()
    dataset = c2root / "datasets-v1/large.pt"
    actor = c2root / "source/models_experiments/j2-65ef0e-DAgger4/actor.pt"
    binary = Path("/usr/bin/sumo")
    if sha256(dataset) != REPLAY_SHA or sha256(actor) != ACTOR_SHA256:
        raise ValueError("Incompatible Replay or Actor")
    exclude = c2.read(c2root / "source/exclude.json")
    exclusions = read_checkpoint(dataset)["provenance"]
    weights = read_checkpoint(actor)
    seeds = set(exclude["seed"]) | set(weights["fit_seeds"]) | {r["seed"] for r in exclusions}
    routes = set(exclude["route"]) | set(weights["fit_routes"]) | {r["route"] for r in exclusions}
    for split in ("known", "independent"):
        cases = c2.read(c2root / "value-traces" / split / "states.json")
        seeds.update(s["case"]["seed"] for s in cases)
        routes.update(s["case"]["route"] for s in cases)
    net = c2root / "source/sumo_new/j107_j2/Antwerp.j107-j2.net.xml"
    template = original / "source/traffic/inputs/medium/44002/episode.sumocfg"
    cases = []
    for seed in range(940001, 940161):
        cfg, route = generate_case(root / "inputs" / str(seed), seed, "Medium", template, TRAIN_ROUTE_SHA)
        if seed in seeds or route in routes:
            raise ValueError("Independent seed or route overlap")
        seeds.add(seed)
        routes.add(route)
        cases.append(dict(seed=seed, split="fixed", config=str(cfg), route=route, config_sha256=sha256(cfg),
                          binary_sha256=sha256(binary), net_sha256=sha256(net)))
    c2.write(root / "study/development.json", cases)
    diag = original / "tmp/ai/a7ef77-diagnosis"
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn"), initializer=initialize,
                             initargs=(diag, root, binary, original, actor)) as pool:
        states, terminals = [], []
        for i, (rows, options) in enumerate(pool.map(inspect_case, [(root, binary, actor, c) for c in cases])):
            terminals.extend(rows)
            states.extend(options)
            print("factual scenarios", i+1, "eligible frames", len(states), flush=True)
        c2.write(root / "terminals.json", terminals)
        ref = c2.install_reference(diag)
        chosen = choose(states, ref.CATEGORIES)
        c2.write(root / "initial-panel.json", chosen)
        chosen = extend(pool, root, cases, chosen, root)
        c2.write(root / "states.json", chosen)
        c2.PROTOCOL = ref
        print("selected", dict(Counter(s["category"] for s in chosen)), flush=True)
        c2._run_branches(pool, chosen, root, draws=16)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("output", "selection", "c2", "original"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--workers", type=int, default=10)
    run(p.parse_args())
