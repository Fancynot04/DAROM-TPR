"""Generate synthetic, seedable Antwerp background traffic from audited statistical pools."""

import argparse
from collections import Counter
import csv
from fractions import Fraction
import gzip
from hashlib import sha256
import json
from pathlib import Path
import shutil
from xml.etree import ElementTree as ET

import numpy as np
import yaml

from .empirical_demand import largest_remainders, write_xml
from .observed_background import DESTS, ORIGINS, write_route, write_sumocfg


TIERS = ("Easy", "Medium", "Hard")
REPOSITORY = Path(__file__).resolve().parents[2]


def checked_path(base, spec):
    path = base / spec["file" if "file" in spec else "path"]
    if sha256(path.read_bytes()).hexdigest() != spec["sha256"]:
        raise ValueError(f"Input SHA-256 mismatch: {path}")
    return path


def read_pool(path, origins=ORIGINS):
    groups = {origin: [] for origin in origins}
    with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            groups[row["origin"]].append(row)
    if any(not group for group in groups.values()):
        raise ValueError(f"Missing entrance sample pool: {path}")
    return groups


def stream(version, seed, origin, component):
    key = f"{version}/{seed}/{origin}/{component}".encode("utf-8")
    number = int.from_bytes(sha256(key).digest()[:8], "big")
    return np.random.Generator(np.random.PCG64(number))


def sample_indices(pool, count, rng):
    weights = np.array([int(row["count"]) for row in pool], dtype=float)
    if not np.all(weights > 0):
        raise ValueError("All pool weights must be positive")
    return rng.choice(len(pool), count, p=weights / weights.sum())


def departure_ticks(gap_pool, count, ticks, rng):
    values = np.array([float(row["normalized_gap"]) for row in gap_pool])
    if not np.isfinite(values).all() or values.min() < 0 or not values.any():
        raise ValueError("Gap pool must contain finite non-negative intervals with positive support")
    while True:
        gaps = values[sample_indices(gap_pool, count + 1, rng)]
        if gaps.sum() > 0:
            break
    return np.clip(np.rint(np.cumsum(gaps[:-1]) * (ticks / gaps.sum())), 0, ticks - 1).astype(int)


def generate(config_path, output, demand_seed, sumo_seed, demand_end_s=None, drain_end_s=None, tiers=TIERS):
    config = yaml.safe_load(config_path.read_text())
    shared = config["shared"]
    version = config["schema_version"]
    if version != 1 or shared["arrival"]["method"] != "empirical_origin_normalized_gap_renewal":
        raise ValueError("Unsupported statistical demand schema")
    if len(set(tiers)) != len(tiers) or not tiers or not set(tiers) <= set(TIERS):
        raise ValueError("Choose a non-empty subset of Easy, Medium and Hard")
    if min(demand_seed, sumo_seed) < 0:
        raise ValueError("Seeds must be non-negative")

    timing = shared["time_s"]
    demand_end_s = timing["demand_stop"] if demand_end_s is None else demand_end_s
    drain_end_s = demand_end_s + timing["acceptance_clearance"] if drain_end_s is None else drain_end_s
    if not 0 < demand_end_s < drain_end_s:
        raise ValueError("Require a positive demand horizon followed by a clearance interval")
    if shared["departLane"] != "free" or shared["departPos"] != "base" or shared["desired_speed"]["speedFactor"] != 1:
        raise ValueError("Unsupported departure or desired-speed policy")

    runtime = shared["runtime"]
    if runtime["path_base"] != "repository_root" or runtime["step_s"] != .1:
        raise ValueError("Unsupported runtime path policy or step length")
    network = checked_path(REPOSITORY, runtime["network"])
    detectors = checked_path(REPOSITORY, runtime["detectors"])
    processing_reference = ET.parse(checked_path(REPOSITORY, runtime["audited_processing_source"]))
    entry_detectors = ET.parse(detectors).findall("inductionLoop")
    if len(entry_detectors) != 44 or len({x.get("id") for x in entry_detectors}) != 44:
        raise ValueError("Expected 44 unique E1 detectors")
    vehicle_info = shared["vehicle_joint_pool"]
    gap_info = shared["arrival"]
    vehicles = read_pool(checked_path(config_path.parent, vehicle_info))
    gap_pool = read_pool(checked_path(config_path.parent, gap_info))
    pcu = {"motorbike": .5, "rigid_lorry": 1.5, "trailer_bus": 2}
    types = {kind: dict(params, pcu=pcu.get(kind, 1))
             for kind, params in shared["vehicle_dynamics"].items()}
    expected_processing = {x.tag: x.get("value") for x in processing_reference.findall("processing/*")}
    if expected_processing != runtime["processing"]:
        raise ValueError("Processing settings differ from audited configuration")

    output.mkdir(parents=True, exist_ok=False)
    net_copy = output / network.name
    shutil.copyfile(network, net_copy)
    manifests = {}
    for tier in tiers:
        scenario = config["scenarios"][tier]
        rate = scenario["demand_rate_veh_h"]
        count = round(rate * demand_end_s / 3600)
        quotas = dict(zip(ORIGINS, largest_remainders(
            count, [Fraction(str(shared["origin_probability"][o])) for o in ORIGINS])))
        od = {o: dict(zip(DESTS, largest_remainders(quotas[o],
             [Fraction(str(shared["od_probability_given_origin"][o][d])) for d in DESTS]))) for o in ORIGINS}
        if demand_end_s == timing["demand_stop"] and (quotas != scenario["origin_integer_quotas"]
                                                     or od != scenario["od_integer_quotas"]):
            raise ValueError(f"Declared and computed original horizon quotas disagree for {tier}")
        rows = []
        provenance = []
        for origin in ORIGINS:
            n = quotas[origin]
            ticks = departure_ticks(gap_pool[origin], n, demand_end_s * 10,
                                    stream(version, demand_seed, origin, "arrivals"))
            destinations = np.repeat(list(DESTS), [od[origin][d] for d in DESTS])
            stream(version, demand_seed, origin, "OD").shuffle(destinations)
            pool = vehicles[origin]
            chosen = sample_indices(pool, n, stream(version, demand_seed, origin, "vehicle"))
            for index, (tick, destination, pool_index) in enumerate(zip(ticks, destinations, chosen, strict=True)):
                record = pool[pool_index]
                kind = record["kind"]
                length_dm = round(float(record["length_m"]) * 10)
                speed = float(record["depart_speed_mps"])
                if not (length_dm > 0 and 0 <= speed <= min(runtime["road_limit_kmh"]/3.6, float(types[kind]["maxSpeed"]))):
                    raise ValueError("Joint vehicle sample violates audited length or speed range")
                type_id = f"{kind}_l{length_dm:03d}"
                vehicle_id = f"stat_{tier.lower()}_{origin}_{index:05d}"
                rows.append(dict(id=vehicle_id, origin=origin, dest=str(destination), departure=int(tick)/10,
                                 kind=kind, type_id=type_id, length_dm_clean=length_dm,
                                 length_category=record["vehicle_class"], speed_mps_clean=f"{speed:.6f}"))
                provenance.append(dict(vehicle_id=vehicle_id, synthetic=True, origin=origin,
                    destination=str(destination), departure_s=f"{int(tick)/10:.1f}", vehicle_class=record["vehicle_class"],
                    type_id=type_id, length_m=record["length_m"], depart_speed_mps=f"{speed:.6f}",
                    source_pool=vehicle_info["file"], origin_pool_row_1based=int(pool_index)+1,
                    pool_row_weight=int(record["count"]), departLane="free",
                    destination_source="shared_empirical_conditional_quota_shuffled",
                    timing_source="empirical_normalized_gap_resample", demand_seed=demand_seed))
        if not rows:
            raise ValueError(f"Empty generated scenario: {tier}")
        folder = output / tier.lower()
        folder.mkdir()
        route = folder / f"Antwerp_J2_{tier.lower()}.rou.xml"
        cfg = folder / f"Antwerp_J2_{tier.lower()}.sumocfg"
        write_route(route, rows, types, depart_lane="free", length_category_key="statisticalLengthClass")
        write_sumocfg(cfg, route, net_copy, dict(step_s=.1, drain_end_s=drain_end_s,
                       lateral_resolution_m=.8, seed=sumo_seed))
        tree = ET.parse(cfg)
        if {x.tag: x.get("value") for x in tree.findall("processing/*")} != expected_processing:
            raise ValueError("Generated processing settings differ from archived settings")
        ET.SubElement(tree.find("input"), "additional-files", value="detectors.add.xml")
        write_xml(cfg, tree.getroot())
        shutil.copyfile(detectors, folder / "detectors.add.xml")
        provenance.sort(key=lambda r: (float(r["departure_s"]), r["vehicle_id"]))
        with (folder / "vehicle-provenance.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(provenance[0]))
            writer.writeheader()
            writer.writerows(provenance)
        written = Counter((trip.get("from"), trip.get("to")) for trip in ET.parse(route).findall("trip"))
        if written != Counter({(o, d): m for o, ds in od.items() for d, m in ds.items() if m}):
            raise ValueError(f"Written trips differ from OD quotas for {tier}")
        manifests[tier] = dict(nominal_veh_h=rate, demand_vehicles=count, origin_quotas=quotas, od_quotas=od)
    hashes = {str(p.relative_to(output)): sha256(p.read_bytes()).hexdigest()
              for p in sorted(output.rglob("*")) if p.is_file()}
    manifest = dict(schema_version=version, input_yaml_sha256=sha256(config_path.read_bytes()).hexdigest(),
        joint_pool_sha256=vehicle_info["sha256"], gap_pool_sha256=gap_info["sha256"],
        numpy_version=np.__version__, seeds=dict(demand=demand_seed, sumo=sumo_seed),
        demand_end_s=demand_end_s, drain_end_s=drain_end_s, held_out_days=config["fit"]["held_out_days"],
        scenarios=manifests, file_sha256=hashes)
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True)+"\n", encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path, help="A new scenario directory")
    parser.add_argument("--demand-seed", required=True, type=int)
    parser.add_argument("--sumo-seed", required=True, type=int)
    parser.add_argument("--demand-end-s", type=int)
    parser.add_argument("--drain-end-s", type=int)
    parser.add_argument("--scenario", choices=(*TIERS, "all"), default="all")
    args = parser.parse_args()
    generate(args.config, args.output, args.demand_seed, args.sumo_seed, args.demand_end_s,
             args.drain_end_s, TIERS if args.scenario == "all" else (args.scenario,))


if __name__ == "__main__":
    main()
