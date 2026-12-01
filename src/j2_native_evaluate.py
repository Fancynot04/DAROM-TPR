"""Evaluate passive SUMO controllers on the First Medium holdout."""
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
from statistics import mean
from xml.etree import ElementTree as ET

from src.envs.stalled import StalledDetector
from src.envs.exit_rules import route_missed_before_step
from src.envs.j2_common import EGO_ROUTE, J2CommonEnv
from src.envs.j2_driving_evaluation import Overtake, front_leader
from src.envs.j2_driving_samples import sample
from src.envs.route_lane_plan import RouteLaneNetwork
from src.j2_driving_behavior import topology_transitions
from src.rewards.events import EMERGENCY_BRAKING_EVENT, STALLED_EVENT

MODES = {"Native": 1621, "Strategic": 513, "Keep": 512}


class PhysicalObserver:
    def __init__(self, plan):
        self.plan = plan
        self.motion = None
        self.maneuver = None
        self.events = []
        self.crossings = []
        self.maneuvers = []

    def observe(self, pre, post):
        a, b = pre["ego"], post["ego"]
        updates = []
        post.update(control={"physical_phase": "observed"}, event_ids=[])
        if not a or not b or a["road"] != b["road"] or a["road"].startswith(":"):
            if self.motion:
                self.motion.update(status="unknown", end_time=post["time"])
                self.motion = None
        else:
            if a["lane"] != b["lane"]:
                self.crossings.append(dict(time=post["time"], source=a["lane_id"], target=b["lane_id"]))
            if not self.motion and (not b["settled"] or a["lane"] != b["lane"]):
                self.motion = dict(event_id=len(self.events) + 1, road=a["road"], source=a["lane"],
                                   start_time=pre["time"], status="pending")
                self.events.append(self.motion)
                leader = front_leader(pre)
                if not self.maneuver and leader:
                    self.maneuver = Overtake(len(self.maneuvers) + 1, None, pre, leader["vehicle_id"])
                    self.maneuver.row["request_ids"] = []
                    self.maneuvers.append(self.maneuver.row)
                if self.maneuver:
                    self.maneuver.row["event_ids"].append(self.motion["event_id"])
            if self.motion:
                post["event_ids"].append(self.motion["event_id"])
                if b["settled"]:
                    done = b["lane"] != self.motion["source"]
                    self.motion.update(status="completed" if done else "returned", target=b["lane"],
                                       end_time=post["time"], active_merge=bool(done and b["road"] == "E75"
                                       and self.motion["source"] == 0 and b["lane"] > 0 and b["merge_lateral_clearance"]))
                    updates.append(dict(event="completed" if done else "interrupted", reason="returned_to_source"))
                    self.motion = None
        if self.maneuver:
            self.maneuver.observe(post, pre, updates, self.plan)
            if self.maneuver.row["end_reason"]:
                self.maneuver = None


def evaluate(traffic, binary, output, seed, mode, index):
    output.mkdir(parents=True, exist_ok=False)
    config = traffic / "inputs" / "medium" / str(seed) / "episode.sumocfg"
    env = J2CommonEnv(config, binary, output, route_sha256=index["files"][str(seed)]["route_sha256"])
    world = env.world = env.j2_world
    if world.runtime["config_sha256"] != index["files"][str(seed)]["config_sha256"]:
        raise ValueError("First config hash mismatch")
    world.lanechange_output = (output / "lanechanges.xml").resolve()
    conn = world.start()
    sim, vehicle = conn.simulation, conn.vehicle
    try:
        while "ego" not in vehicle.getIDList():
            world.step()
            if sim.getTime() >= 1200:
                raise ValueError("Ego insertion failed")
        route = tuple(vehicle.getRoute("ego"))
        if route != EGO_ROUTE or vehicle.getLaneChangeMode("ego") != 1621:
            raise RuntimeError("Unexpected initial route or laneChangeMode")
        if mode != "Native":
            vehicle.setLaneChangeMode("ego", MODES[mode])
        vt = ET.parse(world.input_route).find("vType[@id='ego']")
        runtime = dict(world.runtime, route_edges=route, vtype=vt.attrib, type_id=vehicle.getTypeID("ego"),
                       car_follow=vt.get("carFollowModel", sim.getOption("default.carfollowmodel")),
                       lane_model=vt.get("laneChangeModel", "SL2015"), lc_sublane=vehicle.getParameter(
                           "ego", "laneChangeModel.lcSublane"), insertion_speed=vehicle.getSpeed("ego"),
                       insertion_time=sim.getTime(), insertion_lane=vehicle.getLaneID("ego"),
                       speed_mode=vehicle.getSpeedMode("ego"), lane_mode=vehicle.getLaneChangeMode("ego"),
                       physics={name: getattr(vehicle, "get" + name)("ego") for name in
                                ("Length", "Width", "Accel", "Decel", "MaxSpeed", "MaxSpeedLat", "SpeedFactor")})
        if (runtime["speed_mode"], runtime["lane_mode"], runtime["type_id"]) != (31, MODES[mode], "ego"):
            raise RuntimeError(runtime)
        env.lane_network = RouteLaneNetwork(world.net_file)
        plan = env.lane_network.plan(route, vehicle.getVehicleClass("ego"))
        env.route_lane_plans = {"ego": plan}
        env.active_steps = {"ego": 0}
        observer = PhysicalObserver(plan)
        trace = [sample(env)]
        speeds, free = [], []
        roads = defaultdict(list)
        collisions = []
        stall_detector = StalledDetector(block_grace_s=3.)
        reason = None
        while reason is None:
            pre = trace[-1]
            pos = env._route_lane_position("ego")
            if env.active_steps["ego"] and route_missed_before_step(conn, "ego", plan, pos):
                reason = "Missed Exit"
                break
            speed = pre["ego"]["speed_mps"]
            speeds.append(speed)
            roads[pre["ego"]["road"]].append(speed)
            if pre["lanes"]["current"]["front"] == []:
                free.append(speed)
            leader = front_leader(pre)
            watch = {leader["vehicle_id"]} if leader else set()
            if observer.maneuver:
                watch.add(observer.maneuver.row["original_leader_id"])
            stalled = stall_detector.sample(conn, "ego", sim.getTime(), plan)["would_stall"]
            world.step()
            env.active_steps["ego"] += 1
            hits = sim.getCollidingVehiclesIDList()
            arrivals = sim.getArrivedIDList()
            emergency = sim.getEmergencyStoppingVehiclesIDList()
            post = sample(env, watch, collisions=hits, arrivals=arrivals, emergency_stops=emergency)
            trace.append(post)
            observer.observe(pre, post)
            if "ego" in hits:
                collisions.extend(vars(c) for c in sim.getCollisions() if "ego" in (c.collider, c.victim))
                reason = "Collision"
            elif "ego" in emergency:
                reason = EMERGENCY_BRAKING_EVENT
            elif post["ego"] and (env._route_lane_position("ego") not in plan.signed_changes or
                                  len(speeds) == 1 and route_missed_before_step(conn, "ego", plan,
                                                                                env._route_lane_position("ego"))):
                reason = "Missed Exit"
            elif "ego" in arrivals:
                reason = "Arrived" if pos in plan.signed_changes else "Missed Exit"
            elif not post["ego"]:
                raise RuntimeError("Unexplained Ego disappearance")
            elif stalled:
                reason = STALLED_EVENT
            elif len(speeds) == 2500:
                reason = "Timeout"
        if observer.motion:
            observer.motion.update(status="unknown", end_time=trace[-1]["time"])
        if observer.maneuver:
            observer.maneuver.stop(trace[-1]["time"], reason, unknown=True)
        transitions = topology_transitions(trace)
        with gzip.open(output / "trajectory.jsonl.gz", "wt") as stream:
            for frame in trace:
                stream.write(json.dumps(frame, separators=(",", ":")) + "\n")
        result = dict(mode=mode, seed=seed, runtime=runtime, terminal_reason=reason, duration_s=len(speeds)*.1,
                      mean_speed_mps=mean(speeds), free_mean_mps=mean(free) if free else None,
                      free_samples=len(free), road_speeds={k: [mean(v), len(v)] for k,v in roads.items()},
                      crossings=observer.crossings, events=observer.events, maneuvers=observer.maneuvers, transitions=transitions,
                      collision_records=collisions)
        (output / "summary.json").write_text(json.dumps(result, indent=2))
        print(mode, seed, reason, len(speeds), flush=True)
    finally:
        world.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("traffic", "sumo-binary", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--seed", type=int, action="append", required=True)
    args = parser.parse_args()
    index = json.loads((args.traffic / "input-index.json").read_text())
    if index["tier"] != "Medium" or index["eval_seeds"] != list(range(22001, 22051)):
        raise ValueError("Unexpected First holdout manifest")
    for seed in args.seed:
        if seed not in index["eval_seeds"]:
            raise ValueError(seed)
        for mode in MODES:
            evaluate(args.traffic, args.sumo_binary, args.output / mode / str(seed), seed, mode, index)


if __name__ == "__main__":
    main()
