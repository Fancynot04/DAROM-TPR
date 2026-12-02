"""Evaluate passive SUMO controllers on the First Medium holdout."""
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
from statistics import mean
from xml.etree import ElementTree as ET

from src.experiment_tracking import sha256
from src.envs.stalled import StalledDetector
from src.envs.exit_rules import route_missed_before_step
from src.envs.j2_common import EGO_ROUTE, J2CommonEnv
from src.envs.j2_driving_evaluation import Overtake, front_leader
from src.envs.j2_driving_samples import sample
from src.envs.route_lane_plan import RouteLaneNetwork
from src.j2_driving_behavior import topology_transitions
from src.j2_bc_expert import PilotEnv
from src.j2_implicit_reward import IMPLICIT_CONFIG, neighbor_sample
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


def evaluate(traffic, binary, output, seed, mode, index, *, config=None, record_state=False, score_c5cc6f=False):
    output.mkdir(parents=True, exist_ok=False)
    config = config or traffic / "inputs" / "medium" / str(seed) / "episode.sumocfg"
    env = J2CommonEnv(config, binary, output, route_sha256=index["files"][str(seed)]["route_sha256"])
    world = env.world = env.j2_world
    if world.config_seed != seed or world.runtime["config_sha256"] != index["files"][str(seed)]["config_sha256"]:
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
        pre_action_terminal = False
        while reason is None:
            pre = trace[-1]
            if record_state:
                pre["native_lc_state"] = {str(d): list(vehicle.getLaneChangeState("ego", d)) for d in (-1, 1)}
            pos = env._route_lane_position("ego")
            if env.active_steps["ego"] and route_missed_before_step(conn, "ego", plan, pos):
                reason = "Missed Exit"
                pre_action_terminal = True
                break
            speed = pre["ego"]["speed_mps"]
            if score_c5cc6f:
                front = neighbor_sample(vehicle, "ego", speed, IMPLICIT_CONFIG.following_lookahead)
                pre["reward_front_ttc_s"] = front["ttc_s"]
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
        if score_c5cc6f:
            result.update(reward_version=PilotEnv.reward_version, pre_action_terminal=pre_action_terminal)
        (output / "summary.json").write_text(json.dumps(result, indent=2))
        print(mode, seed, reason, len(speeds), flush=True)
    finally:
        world.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--traffic", type=Path, help="Archived fixed Medium input index")
    source.add_argument("--config", type=Path, help="One independently generated episode configuration")
    parser.add_argument("--route-sha256", help="Expected route hash for --config")
    parser.add_argument("--mode", choices=MODES, action="append")
    parser.add_argument("--record-state", action="store_true", help="Record both TraCI lane-change state bitsets")
    for name in ("sumo-binary", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--seed", type=int, action="append", required=True)
    args = parser.parse_args()
    if args.config:
        if len(args.seed) != 1 or not args.route_sha256:
            parser.error("--config requires one --seed and --route-sha256")
        index = {"files": {str(args.seed[0]): {"route_sha256": args.route_sha256,
                                             "config_sha256": sha256(args.config)}}}
    else:
        index = json.loads((args.traffic / "input-index.json").read_text())
        if index["tier"] != "Medium" or index["eval_seeds"] != list(range(22001, 22051)):
            raise ValueError("Unexpected First holdout manifest")
        if not set(args.seed).issubset(index["eval_seeds"]):
            parser.error("Seed outside archived Medium set")
    for seed in args.seed:
        for mode in args.mode or MODES:
            evaluate(args.traffic, args.sumo_binary, args.output / mode / str(seed), seed, mode, index,
                     config=args.config, record_state=args.record_state)


if __name__ == "__main__":
    main()
