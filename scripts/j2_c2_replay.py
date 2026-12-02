"""Recover factual training Replay from the 65ef0e and a7ef77 archives."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json
from multiprocessing import get_context
from pathlib import Path
import re

import numpy as np
import torch

from src.envs.j2_learning import J2Collector
from src.experiment_tracking import sha256
from src.j2_bc_expert import PilotEnv, expert_request_v2, TERMINALS
from src.j2_bc_cases import generate_case
from src.j2_bc_rollout import run as actor_rollout
from src.j2_checkpoint import read_checkpoint, save_checkpoint
from src.j2_critic_pretrain import CATEGORIES, CONFIG, EXECUTION, FORMAT, data_contract, validate_dataset
from src.j2_first_legal import ACTION_VERSION, LegalReplay, map_proposal
from src.j2_training import EpisodeLog


UUID = re.compile(r"^[0-9a-f]{32}:")
TRAIN_SOURCE = {"expert": (46001, 46200), "student": (52001, 52050)}
STRATA = {
    "expert-train": ("expert", "samples.jsonl.gz"),
    "student-train": ("student", "diagnostic.jsonl.gz"),
}
MAX_LARGE_ROWS = 200000
MIN_LARGE_ROWS = 100000
SUPPLEMENT_SEEDS = tuple(range(930001,930033))
ACTION_LOG_FIELDS = ("agent_step", "time", "lateral_mask", "pre_step_terminal", "raw_action",
                     "effective_action", "legal_mapping", "control", "implicit_reward_state",
                     "intent", "events", "reward", "reward_components", "terminal_reason")


def read(path):
    return json.loads(path.read_text())


def jsonl(path):
    with path.open() as stream:
        yield from map(json.loads, stream)


def normalize(value):
    if isinstance(value, str):
        return UUID.sub("episode:", value)
    if isinstance(value, dict):
        return {k: normalize(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [normalize(v) for v in value]
    return value


def categories(rows, outcome):
    result = {k: torch.zeros(len(rows), dtype=torch.bool) for k in CATEGORIES}
    if outcome in ("Arrived", "Collision"):
        key = "arrival_terminal" if outcome == "Arrived" else "collision_terminal"
        result[key][-1] = True
    if outcome == "Collision":
        result["precollision"][max(0, len(rows)-30):len(rows)-1] = True
    for i, row in enumerate(rows):
        state = row["implicit_reward_state"]
        ttc = state["front"]["ttc_s"]
        result["danger_follow"][i] = ttc is not None and ttc < 3
        result["low_speed"][i] = state["lane"] == "E75_0" and row["control"]["pre"]["speed"] < 1.
        rule = row.get("rule")
        if rule is not None:
            result["merge_wait"][i] = rule == 0
            result["merge_opportunity"][i] = rule == 1
    return result


def tail_coverage(rows, flags, outcome):
    danger = int(flags["danger_follow"].sum())
    speed = [row["control"]["pre"]["speed"] for row in rows]
    recovering = 0
    last = -1000
    for i in torch.where(flags["low_speed"])[0].tolist():
        if i <= last:
            continue
        for j in range(i+1,min(len(speed)-9,i+91)):
            if min(speed[j:j+10]) >= 5.:
                recovering += 1
                last = j+9
                break
    return {"danger_steps":danger,
            "danger_brake_in_arrival": sum(bool(flags["danger_follow"][i]) and row["effective_action"][0]<=-2.
                                           for i,row in enumerate(rows)) if outcome=="Arrived" else 0,
            "low_speed_recovery_events":recovering}


def _check_runtime(manifest, runtime):
    pinned = ("version", "seed", "step_s", "speed_mode", "lane_change_mode", "lateral_interval_steps",
              "observation_schema", "action_version", "lane_change_request", "reward_version", "reward_parameters",
              "binary_sha256", "config_sha256", "input_route_sha256", "net_sha256")
    for key in pinned:
        if normalize(runtime[key]) != normalize(manifest[key]):
            raise ValueError(f"Archive runtime mismatch for {key}")


def recover_episode(job):
    entry, binary, out = job
    torch.set_num_threads(1)
    seed = entry["seed"]
    source = Path(entry["source_path"])
    summary = read(source / "summary.json")
    runtime = summary["runtime"]
    if (summary["seed"] != seed or float(summary["gamma"]) != CONFIG.gamma or
            runtime["input_route_sha256"] != entry["route"] or sha256(binary) != runtime["binary_sha256"]):
        raise ValueError("Historical episode provenance differs")
    archive = source / "steps.jsonl"
    if sha256(source / entry["source_label_file"]) != entry["samples_sha256"]:
        raise ValueError("65ef0e manifest source hash mismatch")
    output = out / f"{seed}.pt"
    env = PilotEnv(Path(runtime["config"]), binary, out / "worlds" / str(seed), route_sha256=entry["route"])
    collector = J2Collector(env)
    replay = LegalReplay(2500, seed)
    log = EpisodeLog()
    rows = []
    ended = False
    try:
        collector.reset()
        _check_runtime(runtime, env.j2_world.runtime)
        for expected in jsonl(archive):
            if ended:
                raise ValueError("Historical action log continues after terminal")
            frame = env.decision_frame()
            ctrl = env.control_state("ego")
            rule = None
            if (ctrl.road == "E75" and frame.lateral_mask and frame.bounds[1] == 5.
                    and ctrl.physical_phase == "idle" and ctrl.request_phase != "live"
                    and env.world.conn.vehicle.getLaneIndex("ego") == 0 and not env.has_pre_action_missed_exit()):
                _, direction, valid = expert_request_v2(env, frame)
                if valid:
                    rule = direction
            proposal = np.array([expected["raw_action"][0], expected["legal_mapping"]["before"]], dtype=np.float32)
            result = collector.step(frame, map_proposal(frame, proposal))
            actual = log.record(result, frame, expected["episode"], expected["control_step"])
            fields = [k for k in ACTION_LOG_FIELDS if normalize(actual.get(k)) != normalize(expected.get(k))]
            if fields:
                raise ValueError(f"Unverified seed {seed} tick {expected['agent_step']}: {fields}")
            if result.advanced:
                rows.append({**actual, "rule": rule})
            for transition in result.transitions:
                replay.add(transition)
            ended = result.done
        outcome = summary["terminal_reason"]
        if (not ended or collector.pending is not None or len(replay) != entry["frames"] or
                len(rows) != len(replay) or log.reason != outcome or outcome != entry["terminal"]):
            raise ValueError("Unverified closure or effective transition count")
        fields = replay.state_dict()["data"]
        terminal = rows[-1]["reward_components"]["r_terminal"]
        if terminal != TERMINALS[outcome] and expected["reward_components"]["r_terminal"] != TERMINALS[outcome]:
            raise ValueError("Unverified terminal settlement")
        flags=categories(rows,outcome)
        data = dict(format=FORMAT, contract=data_contract(), data=fields,
                    episode_id=torch.full((len(replay),), seed, dtype=torch.long),
                    categories=flags,
                    provenance={"source": entry["source"], "seed": seed, "route": entry["route"], "outcome": outcome,
                                "steps": len(replay), "steps_sha256": sha256(archive),
                                "config_sha256": runtime["config_sha256"], "binary_sha256": runtime["binary_sha256"],
                                "source_label_sha256": entry["samples_sha256"], "factual_prefix_verified": True,
                                **tail_coverage(rows,flags,outcome)})
        validate_dataset(data)
        save_checkpoint(output,data)
        return {"seed":seed,"accepted":True,"file":str(output),"sha256":sha256(output),**data["provenance"]}
    finally:
        env.close()


def _recover_logged(job):
    entry, _, _ = job
    try:
        return recover_episode(job)
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        return {"seed":entry["seed"], "source":entry["source"], "accepted":False, "reason":str(exc)}


def select_historical(manifest, excluded, max_episodes=None):
    jobs = []
    seen_seeds = set()
    seen_routes = set()
    for group, (source, filename) in STRATA.items():
        lo, hi = TRAIN_SOURCE[source]
        entries = manifest["groups"][group]["episodes"]
        if {v["seed"] for v in entries} & set(excluded["seed"]) or {v["route"] for v in entries} & set(excluded["route"]):
            raise ValueError("An evaluation seed or route appears in 65ef0e fit episodes")
        for v in entries:
            if (v["seed"] in seen_seeds or v["route"] in seen_routes or not lo <= v["seed"] <= hi
                    or v["source"] != source or v["split"] != "train"):
                raise ValueError("Invalid or duplicated archive episode")
            seen_seeds.add(v["seed"])
            seen_routes.add(v["route"])
            jobs.append({**v,"source_label_file":filename})
    if max_episodes is not None:
        return [v for source, _ in STRATA.values() for v in [x for x in jobs if x["source"] == source][:max_episodes]]
    return jobs


def recover(args):
    args.output.mkdir(parents=True, exist_ok=False)
    entries = select_historical(read(args.manifest),read(args.exclude),args.max_episodes)
    work = [(entry,args.sumo_binary,args.output) for entry in entries]
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=get_context("spawn")) as pool, (
            args.output / "manifest.jsonl").open("x",buffering=1) as stream:
        for result in pool.map(_recover_logged,work):
            stream.write(json.dumps(result,allow_nan=False)+"\n")


def _supplement_episode(job):
    seed,config,route,binary,actor,output=job
    torch.set_num_threads(1)
    replay=LegalReplay(2500,seed)
    original=J2Collector.step
    annotations={}
    def collect(self,frame,action):
        ctrl=self.env.control_state("ego")
        if (ctrl.road=="E75" and frame.lateral_mask and frame.bounds[1]==5. and ctrl.physical_phase=="idle"
                and ctrl.request_phase!="live" and self.env.world.conn.vehicle.getLaneIndex("ego")==0
                and not self.env.has_pre_action_missed_exit()):
            _,choice,valid=expert_request_v2(self.env,frame)
            if valid:
                annotations[frame.observation.active_step]=choice
        result=original(self,frame,action)
        for transition in result.transitions:
            replay.add(transition)
        return result
    J2Collector.step=collect
    path=output/"episodes"/str(seed)
    try:
        actor_rollout(config,binary,path,route,"eval",actor,sample_seed=seed+500000 if seed%2==0 else None)
    finally:
        J2Collector.step=original
    summary=read(path/"summary.json")
    rows=[{**r,"rule":annotations.get(r["agent_step"])} for r in jsonl(path/"steps.jsonl") if not r["pre_step_terminal"]]
    outcome=summary["terminal_reason"]
    flags=categories(rows,outcome)
    if len(rows)!=len(replay) or len(rows)!=summary["episode_steps"] or not replay.data["terminated"][len(replay)-1]:
        raise ValueError("Supplement episode does not reconcile")
    state=dict(format=FORMAT,contract=data_contract(),data=replay.state_dict()["data"],categories=flags,
               episode_id=torch.full((len(replay),),seed,dtype=torch.int64),
               provenance=dict(source="independent-train-supplement",seed=seed,route=route,outcome=outcome,
                               steps=len(rows),steps_sha256=sha256(path/"steps.jsonl"),
                               configuration=sha256(config),**tail_coverage(rows,flags,outcome)))
    validate_dataset(state)
    dest=output/f"{seed}.pt"
    save_checkpoint(dest,state)
    return dict(seed=seed,accepted=True,sha256=sha256(dest),**{k:v for k,v in state["provenance"].items() if k!="seed"})


def supplement(args):
    args.output.mkdir(parents=True,exist_ok=False)
    exclude=read(args.exclude)
    if set(SUPPLEMENT_SEEDS)&set(exclude["seed"]):
        raise ValueError("Supplement seeds overlap evaluation")
    work=[]
    seeds = SUPPLEMENT_SEEDS if args.max_episodes is None else SUPPLEMENT_SEEDS[:args.max_episodes]
    for seed in seeds:
        tier=("Easy","Medium","Medium","Hard")[seed%4]
        config,route=generate_case(args.output/"inputs"/str(seed),seed,tier,args.template,args.template_route_sha256)
        if route in exclude["route"]:
            raise ValueError("Supplement route overlaps evaluation")
        work.append((seed,config,route,args.sumo_binary,args.actor,args.output))
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=get_context("spawn")) as pool, (
            args.output/"manifest.jsonl").open("x",buffering=1) as log:
        for r in pool.map(_supplement_episode,work):
            log.write(json.dumps(r,allow_nan=False)+"\n")


def _training_snapshot_contract(payload, config):
    expected = data_contract()
    contract = config["contract"]
    executor = contract["executor"]
    for name in ("observation","variant","critic_mode","action_semantics","action_version","reward_version"):
        if contract[name] != expected[name]:
            raise ValueError(f"Archived SAC contract field differs: {name}")
    for name, value in EXECUTION.items():
        actual = executor["lane_change_request"]["duration_s"] if name == "request_duration_s" else executor[name]
        if actual != value:
            raise ValueError(f"Archived SAC executor differs: {name}")
    if contract["sac"] != asdict(CONFIG) or payload["replay"]["capacity"] != CONFIG.replay_capacity:
        raise ValueError("Archived SAC settings differ")
    if payload["replay"]["action_version"] != ACTION_VERSION:
        raise ValueError("Historical SAC has the wrong Replay domain")


def replay_episodes(payload, config, steps, source, annotations=None):
    _training_snapshot_contract(payload,config)
    replay = payload["replay"]
    rows = []
    spans = []
    start = 0
    offset = 0
    data = replay["data"]
    for row in steps:
        if offset == replay["size"] and not (row["pre_step_terminal"] and start < offset and data["terminated"][offset-1]):
            break
        if row["pre_step_terminal"]:
            expected_reward = rows[-1]["reward"] + row["reward"]
        else:
            expected_reward = row["reward"]
            np.testing.assert_array_equal(np.float32(row["effective_action"]),data["action"][offset].numpy())
            if row["lateral_mask"] != bool(data["lateral_mask"][offset]):
                raise ValueError("Archived SAC lateral mask mismatch")
            if annotations is not None:
                match = annotations[offset]
                if (match["seed"], match["step"]) != (row["traffic_seed"], row["agent_step"]):
                    raise ValueError("Replay annotation coordinates disagree")
                rule = match["rule"]
                if (rule and rule["valid"] and match["bounds"][1] == 5. and match["physical_phase"] == "idle"
                        and match["request_phase"] != "live"):
                    row = {**row, "rule":rule["direction"]}
            offset += 1
            rows.append(row)
        deferred = not row["terminal_reason"] and bool(data["terminated"][offset-1])
        if not deferred and np.float32(expected_reward) != float(data["reward"][offset-1]):
            raise ValueError("Archived SAC reward mismatch")
        if row["terminal_reason"]:
            if not data["terminated"][offset-1]:
                raise ValueError("Archived SAC terminal flag mismatch")
            seq = rows[start:offset]
            seed = seq[0]["traffic_seed"]
            spans.append((start,offset,seed,row["terminal_reason"],categories(seq,row["terminal_reason"])))
            start = offset
    if offset != replay["size"] or len(spans) != int(data["terminated"].sum()) or data["truncated"].any():
        raise ValueError("Archived SAC span boundaries disagree")
    result = []
    for start,end,seed,reason,flags in spans:
        result.append(dict(format=FORMAT,contract=data_contract(),data={k:v[start:end] for k,v in data.items()},
                           episode_id=torch.full((end-start,),seed,dtype=torch.int64),categories=flags,
                           provenance={"source":source,"seed":seed,"route":config["contract"]["traffic"]["input_route_sha256"],
                                       "outcome":reason,"steps":end-start,"slot_start":start,"slot_end":end,
                                       **tail_coverage(rows[start:end],flags,reason)}))
    pending = None
    if spans[-1][1] < offset:
        first = spans[-1][1]
        seq = rows[first:offset]
        seed = seq[0]["traffic_seed"]
        pending = dict(format=FORMAT,contract=data_contract(),data={k:v[first:offset] for k,v in data.items()},
                       episode_id=torch.full((offset-first,),seed,dtype=torch.int64),categories=categories(seq,None),
                       provenance={"source":source,"seed":seed,"route":config["contract"]["traffic"]["input_route_sha256"],
                                   "outcome":None,"steps":offset-first,"slot_start":first,"slot_end":offset})
    return result,pending


def compact(parts):
    return dict(format=FORMAT,contract=data_contract(),
                data={k:torch.cat([v["data"][k] for v in parts]) for k in LegalReplay.SHAPES},
                categories={k:torch.cat([v["categories"][k] for v in parts]) for k in CATEGORIES},
                episode_id=torch.cat([torch.full(v["episode_id"].shape,i,dtype=torch.int64) for i,v in enumerate(parts)]),
                provenance=[v["provenance"] for v in parts])


def _slice_parts(parts, size):
    result = []
    remaining = size
    for part in parts:
        length = len(part["episode_id"])
        end = min(remaining,length)
        item = dict(part, data={k:v[:end] for k,v in part["data"].items()},
                    episode_id=part["episode_id"][:end], categories={k:v[:end].clone() for k,v in part["categories"].items()},
                    provenance=dict(part["provenance"],steps=end))
        if end < length:
            item["provenance"].update(outcome=None,slot_end=item["provenance"]["slot_start"]+end)
            item["categories"]["precollision"].zero_()
        result.append(item)
        remaining -= end
        if not remaining:
            return result
    raise ValueError("Not enough archived prefix")


def build(args):
    torch.set_num_threads(1)
    excluded = read(args.exclude)
    args.output.mkdir(parents=True,exist_ok=False)
    root = args.a7ef77
    c1 = root / "tmp/ai/a7ef77-c1/recovered"
    capture = read(c1 / "capture.json")["verification"]
    if not all(capture[k] for k in ("training_contract_exact","critic_checkpoints_exact","original_steps.jsonl_exact")):
        raise ValueError("C1 Replay reconstruction is unverified")
    dagger = root / "study/DAgger-SAC"
    scratch = root / "study/SAC-Scratch"
    a,tail = replay_episodes(read_checkpoint(c1/"10000.pt"),read(dagger/"config.json"),
                             jsonl(dagger/"steps.jsonl"),"a7ef77-dagger",list(jsonl(c1/"transition-context.jsonl")))
    scratch_path = scratch / "resume-latest.pt"
    b, _ = replay_episodes(read_checkpoint(scratch_path),read(scratch/"config.json"),
                            jsonl(scratch/"steps.jsonl"),"a7ef77-scratch")
    exact5k = read_checkpoint(c1/"5000-prefill.pt")["replay"]["data"]
    base = compact(_slice_parts(a+([tail] if tail else []),5000))
    if not all(torch.equal(value, base["data"][k]) for k,value in exact5k.items()):
        raise ValueError("C2-A Replay differs from the C1 prefill snapshot")
    teaching = []
    for store in (args.supplementary,args.recovered):
        if store is None:
            continue
        for row in jsonl(store / "manifest.jsonl"):
            if not row["accepted"]:
                continue
            path=store/f'{row["seed"]}.pt'
            if sha256(path) != row["sha256"]:
                raise ValueError("Recovered history archive hash mismatch")
            item=read_checkpoint(path)
            validate_dataset(item)
            teaching.append(item)
    parts=a+([tail] if tail else [])
    remaining=MAX_LARGE_ROWS-sum(len(v["episode_id"]) for v in parts)
    for item in teaching:
        n=len(item["episode_id"])
        if n<=remaining:
            parts.append(item)
            remaining-=n
    # Prioritize complete collision/stall/arrival episodes while retaining all three outcomes.
    groups = {kind:[v for v in b if v["provenance"]["outcome"]==kind]
              for kind in ("Collision","Stalled","Arrived","Missed Exit")}
    while any(groups.values()):
        for kind in groups:
            if groups[kind]:
                part=groups[kind].pop(0)
                n=len(part["episode_id"])
                if n<=remaining:
                    parts.append(part)
                    remaining-=n
    large = compact(parts)
    for part in parts:
        info = part["provenance"]
        if info["seed"] in excluded["seed"] or info["route"] in excluded["route"]:
            raise ValueError(f"Evaluation overlap in {info}")
    nbase,nlarge=(validate_dataset(value) for value in (base,large))
    if nbase != 5000 or (not args.smoke and not MIN_LARGE_ROWS<=nlarge<=MAX_LARGE_ROWS):
        raise ValueError(f"Replay size gate failed: {nbase}, {nlarge}")
    for name,value in (("original-5k",base),("large",large)):
        path=args.output/f"{name}.pt"
        save_checkpoint(path,value)
    summary = {name:{"rows":len(value["episode_id"]),
                     "by_source":dict(Counter({src:sum(p["steps"] for p in value["provenance"] if p["source"]==src)
                                               for src in set(p["source"] for p in value["provenance"])})),
                     "episodes_by_outcome":dict(Counter(p["outcome"] or "open" for p in value["provenance"])),
                     "categories":{k:int(v.sum()) for k,v in value["categories"].items()},
                     "coverage":{k:sum(p.get(k,0) for p in value["provenance"])
                                 for k in ("danger_brake_in_arrival","low_speed_recovery_events")},
                     "sha256":sha256(args.output/f"{name}.pt")}
               for name,value in (("original-5k",base),("large",large))}
    (args.output/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    command=parser.add_subparsers(dest="command",required=True)
    collect=command.add_parser("recover")
    for name in ("manifest","exclude","sumo-binary","output"):
        collect.add_argument("--"+name,type=Path,required=True)
    collect.add_argument("--workers",type=int,default=12)
    collect.add_argument("--max-episodes",type=int)
    extra=command.add_parser("supplement")
    for name in ("exclude","sumo-binary","template","output","actor"):
        extra.add_argument("--"+name,type=Path,required=True)
    extra.add_argument("--template-route-sha256",required=True)
    extra.add_argument("--workers",type=int,default=8)
    extra.add_argument("--max-episodes",type=int,choices=range(1,33),help="Bound a supplementary collection smoke test")
    assembly=command.add_parser("build")
    for name in ("a7ef77","exclude","output"):
        assembly.add_argument("--"+name,type=Path,required=True)
    assembly.add_argument("--recovered",type=Path)
    assembly.add_argument("--supplementary",type=Path)
    assembly.add_argument("--smoke",action="store_true")
    args=parser.parse_args()
    {"recover":recover,"build":build,"supplement":supplement}[args.command](args)


if __name__=="__main__":
    main()
