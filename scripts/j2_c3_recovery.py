"""Complete the fixed panel using verified low-speed recoveries across the whole route."""
from collections import Counter
from itertools import combinations
from pathlib import Path

from scripts import j2_c2_evaluate as c2


def observed_recovery(path):
    speed = [r["control"]["pre"]["speed"] for r in c2.PROTOCOL.rows(path / "steps.jsonl")]
    for i,v in enumerate(speed):
        if v >= 1:
            continue
        for j in range(i+1,min(i+91,len(speed)-9)):
            if min(speed[j:j+10]) >= 5:
                return i,j
    return None


def scan_recovery(case_and_output):
    case, output, root = case_and_output
    ref = c2.PROTOCOL
    for policy in (0,10000):
        folder = ref.episode(root,case["split"],case["seed"],policy)
        event = observed_recovery(folder)
        if event is not None:
            start, recovered = event
            state, = ref.scanned((case,policy,[(start,"recovery")],output))
            state["recovery_verified_at_step"] = recovered
            return state
    return None


def complete_panel(initial, recoveries):
    recoveries = sorted((s for s in recoveries if s),key=lambda s:s["id"])
    if len(initial) != 80 or len(recoveries)<10:
        raise ValueError("Expected 80 initial states and at least 10 verified recoveries")
    # The first two factual manifest entries were already dispatched before the coverage audit.
    fixed = {s["case"]["seed"] for s in initial[:2]}
    recoveries = [s for s in recoveries if s["case"]["seed"] not in fixed]
    best = None
    for selected in combinations(recoveries,10):
        used = {s["case"]["seed"] for s in selected}
        keep = [s for s in initial if s["case"]["seed"] not in used and s["category"]!="recovery"]
        counts = Counter(s["category"] for s in keep)
        while len(keep)>70:
            eligible = [i for i,s in enumerate(keep) if s["case"]["seed"] not in fixed]
            index = max(eligible,key=lambda i:(counts[keep[i]["category"]],i))
            counts[keep[index]["category"]] -= 1
            keep.pop(index)
        if len(keep)!=70:
            continue
        imbalance = sum((counts[k]-10)**2 for k in {s["category"] for s in initial if s["category"]!="recovery"})
        if best is None or imbalance<best[0]:
            best = imbalance, keep+list(selected)
    if best is None:
        raise ValueError("Insufficient disjoint recovery scenarios")
    panel = best[1]
    if len({s["case"]["seed"] for s in panel})!=80 or len({s["case"]["route"] for s in panel})!=80:
        raise ValueError("Duplicate validation scenario")
    return panel


def extend(pool, root, cases, initial, evidence):
    folder = evidence / "recovery-prefixes"
    folder.mkdir()
    recoveries = list(pool.map(scan_recovery, [(c,folder,root) for c in cases]))
    c2.write(evidence/"recovery-candidates.json",[s for s in recoveries if s])
    return complete_panel(initial,recoveries)
