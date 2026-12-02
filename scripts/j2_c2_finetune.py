"""Conditional 5k-update SAC diagnostic using the selected C2 Critic and Replay."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import json
from multiprocessing import get_context
from pathlib import Path

import torch

from scripts.j2_dagger_sac_study import initialize_worker, evaluate_episode, TRAIN_ROUTE_SHA
from src.envs.j2_learning import J2Collector
from src.experiment_tracking import sha256
from src.j2_bc_expert import PilotEnv
from src.j2_checkpoint import evaluation_payload, read_checkpoint, save_checkpoint
from src.j2_critic_pretrain import CHECKPOINT_KIND, CONFIG, data_contract, make_trainer, validate_dataset
from src.j2_first_legal import ACTION_VERSION, LegalReplay
from src.j2_sac_stages import frozen_audit
from src.j2_training import EpisodeLog, policy_action


ACTOR_NODES = (0,100,500,1000,5000)
MODEL_SEED = 42


def read(path):
    return json.loads(path.read_text())


def materialize(path):
    dataset = read_checkpoint(path)
    n = validate_dataset(dataset)
    arrays = dataset["data"]
    replay = LegalReplay(CONFIG.replay_capacity, MODEL_SEED)
    replay.load_state_dict(dict(version=2,action_version=ACTION_VERSION,capacity=CONFIG.replay_capacity,size=n,
                                position=n%CONFIG.replay_capacity,lateral_count=int(arrays["lateral_mask"].sum()),
                                rng=replay.rng.bit_generator.state,data=arrays))
    return replay,n


def read_selected(gate_path, dataset):
    gate=read(gate_path)
    if gate["pass_gate"] is not True:
        return None
    path=Path(gate["candidate_checkpoint"])
    if sha256(path)!=gate["candidate_sha256"]:
        raise ValueError("Selected C2 Critic hash differs from the independent gate")
    ck=read_checkpoint(path)
    if (ck["kind"]!=CHECKPOINT_KIND or ck["contract"]!=data_contract() or ck["dataset_sha256"]!=sha256(dataset)
            or ck["sac"]!=vars(CONFIG) or ck["actor_optimizer"]["state"] or ck["alpha_optimizer"]["state"]):
        raise ValueError("Selected Critic and Replay do not share the C2 training contract")
    return ck


def _persist(path,data):
    with path.open("x") as stream:
        json.dump(data,stream,indent=2,allow_nan=False)
        stream.write("\n")


def execute(args):
    torch.set_num_threads(1)
    selected=read_selected(args.gate,args.dataset)
    if selected is None:
        print("Independent-value gate did not pass. Actor updates: 0.",flush=True)
        return
    trainer,initialization=make_trainer(args.actor,args.device,MODEL_SEED)
    if frozen_audit(trainer)!=selected["frozen_audit"]:
        raise ValueError("Actor or temperature differs from the pretraining checkpoint")
    trainer.critic.load_state_dict(selected["critic"],strict=True)
    trainer.target_critic.load_state_dict(selected["target_critic"],strict=True)
    trainer.critic_optimizer.load_state_dict(selected["critic_optimizer"])
    trainer.actor.requires_grad_(True).train()
    trainer.log_alpha.requires_grad_(True)
    replay,initial_size=materialize(args.dataset)
    config=args.a7ef77/"source/traffic/inputs/medium/44002/episode.sumocfg"
    pinned=args.a7ef77/"study/development.json"
    cases=[r for r in read(pinned) if r["split"] in ("fixed","prior")]
    if len(cases)!=70 or any(sha256(args.sumo_binary)!=r["binary_sha256"] for r in cases):
        raise ValueError("Expected the pinned a7ef77 70-case driving evaluation")
    args.output.mkdir()
    _persist(args.output/"config.json",dict(selected=read(args.gate),actor=initialization,replay_start=initial_size,
              optimizer={"critic":"restore Adam state", "actor":"fresh Adam", "alpha":"fresh Adam"},
              alpha={"initial":float(trainer.log_alpha.detach().exp()),"during_sac":"standard adaptive update"},
              budget=ACTOR_NODES[-1],cases_sha256=sha256(pinned),seed=MODEL_SEED))
    env=PilotEnv(config,args.sumo_binary,args.output/"sumo",route_sha256=TRAIN_ROUTE_SHA,allow_sumo_seed_override=True)
    collector=J2Collector(env)
    actor_updates=environment_steps=episodes=0
    checkpoint_metrics={}
    try:
        collector.reset(seed=MODEL_SEED)
        env.j2_world.runtime["max_active_steps"]=env.max_active_steps
        with (ProcessPoolExecutor(max_workers=args.workers,mp_context=get_context("spawn"),initializer=initialize_worker) as pool,
              (args.output/"metrics.jsonl").open("x",buffering=1) as metrics,
              (args.output/"steps.jsonl").open("x",buffering=1) as steps):
            def evaluate(node):
                model=args.output/f"actor-update-{node}.pt"
                progress={"steps":environment_steps,"actor_updates":node,"episodes":episodes}
                save_checkpoint(model,evaluation_payload(trainer,progress,env.j2_world.runtime,MODEL_SEED))
                work=[(case,args.sumo_binary,args.output/"driving","C2-SAC",node,model,False) for case in cases]
                observed=list(pool.map(evaluate_episode,work))
                outcomes=Counter(r["reason"] for r in observed)
                checkpoint_metrics[node]=dict(arrivals=outcomes["Arrived"],collisions=outcomes["Collision"],
                                              results=observed,actor_sha256=sha256(model))
                _persist(args.output/f"actor-update-{node}-evaluation.json",checkpoint_metrics[node])
                base=checkpoint_metrics[0]
                arrival_drop=base["arrivals"]-outcomes["Arrived"]
                collision_rise=outcomes["Collision"]-base["collisions"]
                halt=collision_rise>=18 or (arrival_drop>=11 and collision_rise>=7)
                metrics.write(json.dumps(dict(event="checkpoint",node=node,arrivals=outcomes["Arrived"],
                     collisions=outcomes["Collision"],stop=halt,arrival_drop=arrival_drop,collision_increase=collision_rise))+"\n")
                return halt
            evaluate(0)
            log=EpisodeLog()
            halt=False
            while actor_updates<ACTOR_NODES[-1] and not halt:
                frame=env.decision_frame()
                action=policy_action(trainer.actor,frame,args.device,deterministic=False)
                result=collector.step(frame,action)
                environment_steps+=result.advanced
                steps.write(json.dumps(dict(log.record(result,frame,episodes+1,environment_steps),
                                            traffic_seed=env.j2_world.seed),allow_nan=False)+"\n")
                for transition in result.transitions:
                    replay.add(transition)
                    batch=replay.sample(CONFIG.batch_size,args.device)
                    values=trainer.update(batch)
                    actor_updates+=1
                    metrics.write(json.dumps(dict(event="update",actor_updates=actor_updates,environment_steps=environment_steps,
                                                  replay_size=len(replay),**values),allow_nan=False)+"\n")
                    if actor_updates in ACTOR_NODES:
                        halt=evaluate(actor_updates)
                        if halt or actor_updates==ACTOR_NODES[-1]:
                            break
                if result.done and not halt and actor_updates<ACTOR_NODES[-1]:
                    episodes+=1
                    collector.reset(seed=MODEL_SEED+episodes)
                    log=EpisodeLog()
            state=checkpoint_metrics[actor_updates]
            start=checkpoint_metrics[0]
            _persist(args.output/"complete.json",dict(actor_updates=actor_updates,environment_steps=environment_steps,
                      early_stop=halt,eligible_to_propose_long_run=not halt and state["arrivals"]>=start["arrivals"]
                      and state["collisions"]<=start["collisions"]))
            save_checkpoint(args.output/"stop-training-state.pt",dict(kind="j2_c2_sac_diagnostic_stop",
                            actor=trainer.actor.state_dict(),critic=trainer.critic.state_dict(),
                            target_critic=trainer.target_critic.state_dict(),replay=replay.state_dict(),
                            log_alpha=trainer.log_alpha.detach(),
                            progress={"actor_updates":actor_updates,"environment_steps":environment_steps},
                            optimizer={name:getattr(trainer,name+"_optimizer").state_dict()
                                       for name in ("actor","critic","alpha")},mid_episode_exact_resume=False))
    finally:
        env.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("a7ef77","actor","dataset","gate","sumo-binary","output"):
        parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--workers",type=int,default=8)
    parser.add_argument("--device",default="cuda:0")
    args=parser.parse_args()
    for key,value in vars(args).items():
        if isinstance(value,Path):
            setattr(args,key,value.resolve())
    execute(args)


if __name__=="__main__":
    main()
