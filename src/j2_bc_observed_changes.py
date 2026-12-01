"""Count directly observed, settled same-road changes and their local task contribution."""
import argparse
import gzip
import json


def observed_changes(frames):
    prev = pending = None
    settled = 0
    complete = merge = route = 0
    for frame in frames:
        ego = frame["ego"]
        if (not prev or not ego or prev["road"] != ego["road"] or ego["road"].startswith(":")
                or "ego" in frame["teleports"]):
            pending = None
        elif prev["lane"] != ego["lane"]:
            pending = prev
            settled = 0
        if pending is not None:
            settled = settled + 1 if ego["settled"] else 0
            if settled >= 3:
                complete += 1
                if ego["road"] == "E75" and pending["lane"] == 0 and ego["lane"] > 0 and ego["merge_lateral_clearance"]:
                    merge += 1
                elif (pending["min_lane_changes_required"] is not None and ego["min_lane_changes_required"] is not None
                      and ego["min_lane_changes_required"] < pending["min_lane_changes_required"]):
                    route += 1
                pending = None
        prev = ego
    return dict(settled_crossings=complete, active_merges=merge, reduced_route_changes=route)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trajectory", help="Native, Strategic or public executor trajectory.jsonl.gz")
    args = parser.parse_args()
    with gzip.open(args.trajectory, "rt") as stream:
        print(json.dumps(observed_changes(map(json.loads, stream))))
