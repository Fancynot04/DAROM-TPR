"""Group original, valid lateral decisions by maneuver context without changing targets."""
from collections import Counter

import torch


EVENT_MIX = {"ordinary": .40, "merge_wait": .22, "left": .07, "right": .01,
             "preparation": .15, "in_flight": .15}


def decision_groups(records):
    """Return (stratum, event key) per frame. Future requests identify sampling windows only."""
    groups = [None] * len(records)
    preparations = {}
    for i, row in enumerate(records):
        if not row["lat_valid"] or row["lateral_class"] not in (-1, 1):
            continue
        intent = row["feedback"]["intent"]
        request = intent["request_id"]
        if not request or intent["disposition"] != "submitted":
            continue
        road = row["feedback"]["trace"]["road"]
        for j in range(i-5, max(-1, i-21), -5):
            prior = records[j]
            if prior["feedback"]["trace"]["road"] != road or prior["lateral_class"] != 0:
                break
            preparations.setdefault(j, request)
    for i, row in enumerate(records):
        if not row["lat_valid"] or not row["lateral_mask"]:
            continue
        obs = row["obs_actor"]
        direction = row["lateral_class"]
        # Unlinked duplicates and rejected proposals cannot establish an independent request.
        key = i
        if direction:
            kind = "left" if direction == 1 else "right"
            key = row["feedback"]["intent"]["request_id"]
            if not key:
                continue
        elif abs(obs[-3]) == 1 or obs[-2]:
            kind = "in_flight"
        elif i in preparations:
            kind, key = "preparation", preparations[i]
        elif row["feedback"]["trace"]["road"] == "E75" and obs[1] == 0 and row["bounds"][1] == 5:
            kind = "merge_wait"
        else:
            kind = "ordinary"
        groups[i] = kind, (row["seed"], key)
    return groups


def sampling_weights(groups):
    """Equal mass per stratum as configured, then equal mass per event and per frame within it."""
    sizes = Counter(g for g in groups if g is not None)
    distinct = Counter(kind for kind, _ in sizes)
    weights = [EVENT_MIX[g[0]] / (distinct[g[0]] * sizes[g]) if g else 0. for g in groups]
    if not any(weights):
        raise ValueError("No valid lateral decisions")
    return torch.tensor(weights, dtype=torch.double)
