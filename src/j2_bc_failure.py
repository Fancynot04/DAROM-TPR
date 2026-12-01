"""Join diagnostic decisions with synchronized physical frames for one Ego collision."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from src.j2_lane_effectiveness import rows, write


def diagnose(root, output):
    with gzip.open(root / "diagnostic.jsonl.gz", "rt") as stream:
        diagnostics = [json.loads(line) for line in stream]
    folder, = (root / "driving").glob("episode-*")
    trajectory = rows(folder, "trajectory")
    event, = diagnostics[-1]["collisions"]
    other = event["victim"] if event["collider"] == "ego" else event["collider"]
    timeline = []
    for d, frame in zip(diagnostics, trajectory, strict=False):
        assert abs(frame["time"] - d["time"]) < 1e-6
        ego = frame["ego"]
        neighbors = {}
        selected = []
        for side, lane in frame["lanes"].items():
            for role in ("front", "rear"):
                group = lane[role]
                neighbors[side + "_" + role] = group
                selected.extend(dict(side=side, role=role, **n) for n in group or () if n["vehicle_id"] == other)
        delayed = np.reshape(d["delayed"], (30, 3))
        live = np.reshape(d["live"], (30, 3))
        row = dict(step=d["step"], time=d["time"], seconds_before_collision=diagnostics[-1]["time"]-d["time"],
                   speed=ego["speed_mps"], road=ego["lane_id"], age=d["observation_age"],
                   changed_neighbor_slots=int(np.any(np.abs(delayed-live) > 1e-5, axis=1).sum()),
                   delayed=delayed.tolist(), live=live.tolist(), mapping=d["mapping"], intent=d["intent"],
                   actual=d["actual"], control=frame["control"], counterpart=selected, neighbors=neighbors,
                   shadow=d.get("shadow"))
        timeline.append(row)
    if len(timeline) != len(diagnostics) or len(timeline) < 101:
        raise ValueError("Incomplete collision history")
    output.mkdir(parents=True, exist_ok=False)
    with gzip.open(output / "timeline.jsonl.gz", "wt") as stream:
        for row in timeline:
            stream.write(json.dumps(row) + "\n")
    errors = [abs(r["actual"]["requested_acceleration_mps2"] - r["shadow"]["mapped"][0])
              if r["shadow"] else 0. for r in timeline]
    earliest = next((i for i in range(len(errors)-4) if min(errors[i:i+5]) >= 1.), None)
    conflict = next((r["step"] for r in timeline if any(n["ttc_s"] is not None and
                    n["ttc_s"] < 4 for n in r["counterpart"])), None)
    runtime = json.loads((root / "summary.json").read_text())["runtime"]
    write(output / "summary.json", dict(frames=len(timeline), start=timeline[0]["time"],
          last_action=timeline[-1]["time"], collision=event, speed_mode=runtime["speed_mode"],
          lane_change_mode=runtime["lane_change_mode"], first_sustained_shadow_lon_error_step=earliest,
          first_partner_ttc_under_four_step=conflict))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    diagnose(args.episode, args.output)
