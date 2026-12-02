"""Score C2 Critics against shared frozen-policy rollouts in two separate splits."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
import json
from multiprocessing import get_context
from pathlib import Path
from statistics import mean
import sys

import numpy as np
import torch

from scripts.j2_dagger_sac_study import TRAIN_ROUTE_SHA
from src.agents.j2_policy import J2TwinQ
from src.envs.j2_learning import J2Collector
from src.experiment_tracking import sha256
from src.j2_bc_cases import generate_case
from src.j2_bc_rollout import run as actor_rollout
from src.j2_checkpoint import read_checkpoint
from src.j2_critic_pretrain import CHECKPOINT_KIND, CONFIG, NODES, data_contract


DRAW_COUNT = 8
NOVEL_SEEDS = tuple(range(920001, 920033))
ARMS = ("C2-A","C2-B","C2-C")
CASE_PREFERENCES = (("ttc_lt_3",5),("merge_gap",4),("merge_wait",4),("in_flight",2),("recovery",2),
                    ("e75_prepare",1),("slow_leader",1),("free",1))


def read(path):
    return json.loads(path.read_text())


def write(path,data):
    with path.open("x") as f:
        json.dump(data,f,indent=2,allow_nan=False)
        f.write("\n")


def install_reference(path):
    sys.path.insert(0,str(path.resolve()))
    import critic_v2
    return critic_v2


def initialize(diagnostic, root, binary, original):
    global PROTOCOL
    PROTOCOL=install_reference(diagnostic)
    PROTOCOL.initialize(original,None,binary)
    PROTOCOL.ROOT=root
    PROTOCOL.ALPHAS[5000]=float(torch.tensor(CONFIG.initial_alpha).log().exp())


def _factual(job):
    root,binary,actor,case,sampled=job
    seed=case["seed"]
    label=10000 if sampled else 0
    output=root/"study/evaluation"/case["split"]/"DAgger-SAC"/str(label)/"mean"/str(seed)
    limits=[]
    original=J2Collector.step
    def terminal(self,frame,command):
        result=original(self,frame,command)
        for transition in result.transitions:
            if transition.terminated:
                f=transition.frame.observation
                limits.append(dict(seed=seed,sampled=sampled,outcome=result.info["terminal_reason"],
                                   observation=f.actor.tolist(),critic=f.critic.tolist(),
                                   action=transition.action.tolist(),reward=transition.reward))
        return result
    J2Collector.step=terminal
    try:
        actor_rollout(Path(case["config"]),binary,output,case["route"],"eval",actor,
                      sample_seed=800000+seed if sampled else None)
    finally:
        J2Collector.step=original
    if len(limits)!=1:
        raise ValueError("Expected one factual terminal transition per evaluation case")
    return limits[0]


def _scan(job):
    return PROTOCOL.scanned(job)


def _branch(job):
    return PROTOCOL.branch(job)


def _novel(args, root):
    (root/"study").mkdir(parents=True)
    template=args.a7ef77/"source/traffic/inputs/medium/44002/episode.sumocfg"
    data=[]
    seeds=NOVEL_SEEDS[:2] if args.smoke else NOVEL_SEEDS
    for seed in seeds:
        config,route=generate_case(root/"input"/str(seed),seed,"Medium",template,TRAIN_ROUTE_SHA)
        data.append({"seed":seed,"split":"fixed","config":str(config),"route":route,"config_sha256":sha256(config),
                     "net_sha256":sha256(args.frozen_net),"binary_sha256":sha256(args.sumo_binary)})
    excluded=read(args.exclude)
    if set(seeds)-set(excluded["seed"]):
        raise ValueError("Independent evaluation seeds lack a training exclusion")
    for filename in ("original-5k.pt","large.pt"):
        used=read_checkpoint(args.datasets/filename)["provenance"]
        if {r["seed"] for r in used}&set(seeds) or {r["route"] for r in used}&{r["route"] for r in data}:
            raise ValueError("Independent evaluation overlaps training Replay")
    write(root/"study/development.json",data)
    return data


def _pick(states):
    chosen=[]
    used=set()
    for name,quota in CASE_PREFERENCES:
        group=[v for v in states if v["category"]==name]
        if name in ("merge_gap","merge_wait"):
            group=[s for s in group if s["rule"]["lateral_valid"]
                   and s["rule"]["direction"]==(1 if name=="merge_gap" else 0)]
        n=0
        for s in group:
            seed=s["case"]["seed"]
            if seed in used:
                continue
            chosen.append(s)
            used.add(seed)
            n+=1
            if n==quota:
                break
    if len(chosen)<20:
        for s in states:
            if s["case"]["seed"] not in used:
                chosen.append(s)
                used.add(s["case"]["seed"])
                if len(chosen)==20:
                    break
    if len(chosen)!=20:
        raise ValueError("Need twenty distinct independent scenario seeds")
    return chosen


def _run_branches(pool, selected, output, draws=DRAW_COUNT):
    ref=PROTOCOL
    out=output/"rollouts"
    out.mkdir(parents=True,exist_ok=False)
    work=[(state,"dagger_sampled",label,action,draw,state,out)
          for state in selected for label,action in ref.candidates(state).items() for draw in range(draws)]
    with (output/"branches.jsonl").open("x",buffering=1) as log:
        for row in pool.map(_branch,work):
            log.write(json.dumps(row,allow_nan=False)+"\n")


def traces(args):
    global PROTOCOL
    PROTOCOL=install_reference(args.diagnostic)
    args.output.mkdir()
    known=args.output/"known"
    known.mkdir()
    states=read(args.diagnostic/"counterfactual/states.json")
    ids={s["id"] for s in read(args.diagnostic/"counterfactual/branch-candidates.json")}
    selected=[s for s in states if s["id"] in ids]
    if len(selected)!=20:
        raise ValueError("Expected a7e8b7's twenty verified states")
    if args.smoke:
        selected=selected[:1]
    draws=2 if args.smoke else DRAW_COUNT
    write(known/"states.json",selected)
    context=get_context("spawn")
    # Development and independent sets share exactly the same policy and paired RNG draws.
    novel=args.output/"independent"
    independent_cases=_novel(args,novel)
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=context,initializer=initialize,
                             initargs=(args.diagnostic,novel,args.sumo_binary,args.a7ef77)) as pool:
        terminals=list(pool.map(_factual,[(novel,args.sumo_binary,args.actor,c,sampled)
                                         for c in independent_cases for sampled in (False,True)]))
        write(novel/"terminals.json",terminals)
        folder=novel/"states"
        folder.mkdir()
        scan_jobs=[(case,policy,choices,folder) for case,policy,choices in PROTOCOL.shortlist(novel)]
        candidates=[s for result in pool.map(_scan,scan_jobs) for s in result]
        chosen=candidates[:1] if args.smoke else _pick(candidates)
        if not chosen:
            raise ValueError("No eligible independent states")
        write(novel/"states.json",chosen)
        _run_branches(pool,chosen,novel,draws)
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=context,initializer=initialize,
                             initargs=(args.diagnostic,args.a7ef77,args.sumo_binary,args.a7ef77)) as pool:
        _run_branches(pool,selected,known,draws)


def _metrics(scenarios, truth):
    stats=Counter()
    correlations=[]
    for ident,predicted in scenarios.items():
        values=truth[ident]
        for a,b in combinations(predicted,2):
            q=predicted[a]["min_q"]-predicted[b]["min_q"]
            g=values[a]["soft"]-values[b]["soft"]
            stats["pairs"]+=1
            stats["q1_q2_disagree"]+=(predicted[a]["q1"]-predicted[b]["q1"])*(predicted[a]["q2"]-predicted[b]["q2"])<0
            stats["ties"]+=min(abs(q),abs(g))<=1e-7
            stats["agree"]+=q*g>0 and min(abs(q),abs(g))>1e-7
        choices=list(predicted)
        x=[predicted[k]["min_q"] for k in choices]
        y=[values[k]["soft"] for k in choices]
        if max(y)-min(y)>1e-7:
            stats["top_n"]+=1
            stats["top_match"]+=max(y)-values[max(choices,key=lambda k:predicted[k]["min_q"])]["soft"]<=1e-7
        rx,ry=(_ranks(v) for v in (x,y))
        if rx.std() and ry.std():
            correlations.append(float(np.corrcoef(rx,ry)[0,1]))
    return {**dict(stats),"mean_spearman":mean(correlations) if correlations else None,
            "state_spearman_n":len(correlations),"states":len(scenarios)}


def _ranks(values):
    return np.array([sum(b<a for b in values)+.5*(sum(b==a for b in values)-1) for a in values])


def _paired_lower(candidate,baseline,truth):
    variables=[]
    for key in candidate:
        a=_metrics({key:candidate[key]},truth).get("agree",0)
        b=_metrics({key:baseline[key]},truth).get("agree",0)
        variables.append((a-b)/3)
    rng=np.random.default_rng(22641)
    differences=rng.choice(variables,(10000,len(variables)),replace=True).mean(axis=1)
    return {"mean_difference":mean(variables),"lower95":float(np.quantile(differences,.025)),
            "upper95":float(np.quantile(differences,.975))}


def _score(path, states, groups, terminal):
    s=read_checkpoint(path)
    if s["kind"]!=CHECKPOINT_KIND or s["contract"]!=data_contract() or s["sac"]!=vars(CONFIG):
        raise ValueError("Incompatible C2 critic checkpoint")
    model=J2TwinQ("live").eval()
    model.load_state_dict(s["critic"],strict=True)
    predictions={}
    with torch.no_grad():
        for ident,options in groups.items():
            case=states[ident]["decision"]
            t=lambda value:torch.tensor(value,dtype=torch.float32)
            aa=t([v["action"] for v in options.values()])
            q1,q2=model(t(case["critic"]).expand(len(aa),-1),aa,t(case["actor"]).expand(len(aa),-1))
            predictions[ident]={k:dict(q1=float(b),q2=float(c),min_q=float(min(b,c)))
                                for k,b,c in zip(options,q1,q2)}
        terminals=[r for r in terminal if r["outcome"]=="Collision"]
        p={}
        if terminals:
            obs=torch.tensor([r["critic"] for r in terminals],dtype=torch.float32)
            actions=torch.tensor([r["action"] for r in terminals],dtype=torch.float32)
            q1,q2=model(obs,actions)
            expected=torch.tensor([r["reward"] for r in terminals])
            p=dict(n=len(terminals),mean_q1=float(q1.mean()),mean_q2=float(q2.mean()),
                   target_mean=float(expected.mean()),min_q_mae=float((torch.minimum(q1,q2)-expected).abs().mean()))
    return predictions,p


def _dataset(root, split):
    folder=root/split
    states={s["id"]:s for s in read(folder/"states.json")}
    raw=defaultdict(list)
    with (folder/"branches.jsonl").open() as f:
        for row in map(json.loads,f):
            state=states[row["id"]]
            if any(row[k]!=state[k] for k in ("prestate_sha256","sumo_xml_sha256")):
                raise ValueError("Counterfactual equality proof failed")
            raw[row["id"],row["label"]].append(row)
    groups=defaultdict(dict)
    for (ident,label), rows in raw.items():
        if sorted(r["draw"] for r in rows)!=list(range(DRAW_COUNT)):
            raise ValueError("Unexpected common-random-number draw coverage")
        r=rows[0]
        groups[ident][label]=dict(action=[r["long"],r["lat"]],soft=mean(r["soft"] for r in rows),
                                  environment=mean(r["env_sac_clock"] for r in rows),
                                  entropy=mean(r["entropy"] for r in rows))
    if set(groups)!=set(states) or any(len(x)!=3 for x in groups.values()):
        raise ValueError("Incomplete independent action coverage")
    return states,groups


def learning_curves(models, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import csv
    keys=("q1_loss","q2_loss","td_abs_mean","td_abs_max","q1_mean","q2_mean")
    rows=[]
    for arm in ARMS:
        folder=models/arm
        windows=defaultdict(list)
        with (folder/"metrics.jsonl").open() as stream:
            for row in map(json.loads,stream):
                if row["event"]=="update":
                    windows[((row["update"]-1)//100+1)*100].append(row)
        for upper, values in windows.items():
            rows.append(dict(arm=arm,update=upper,**{k:max(r[k] for r in values) if k=="td_abs_max"
                                                    else mean(r[k] for r in values) for k in keys}))
    if not rows:
        raise ValueError("Missing Critic learning curves")
    with (output/"training-curves.csv").open("x",newline="") as stream:
        w=csv.DictWriter(stream,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    figure,axes=plt.subplots(1,3,figsize=(11,3.5),layout="constrained")
    for arm in ARMS:
        values=[r for r in rows if r["arm"]==arm]
        steps=[r["update"] for r in values]
        for ax,title,key in zip(axes,("Twin-Q MSE","Mean absolute TD","Max absolute TD"),
                                ("q1_loss","td_abs_mean","td_abs_max")):
            y=[r[key]+(r["q2_loss"] if key=="q1_loss" else 0) for r in values]
            ax.plot(steps,y,label=arm)
            ax.set_title(title)
            ax.set_xlabel("Critic updates")
            ax.set_yscale("log")
            ax.grid(alpha=.2)
    axes[0].legend()
    figure.savefig(output/"training-curves.png",dpi=160)
    plt.close(figure)


def score(args):
    torch.set_num_threads(1)
    args.output.mkdir()
    data={k:_dataset(args.traces,k) for k in ("known","independent")}
    terminal=read(args.traces/"independent/terminals.json")
    scores={k:{} for k in data}
    predictions={k:{} for k in data}
    for split,(states,groups) in data.items():
        for arm in ARMS:
            for step in NODES:
                key=f"{arm}:{step}"
                path=args.models/arm/f"update-{step}.pt"
                q,collisions=_score(path,states,groups,terminal if split=="independent" else [])
                predictions[split][key]=q
                scores[split][key]=dict(metrics=_metrics(q,groups),collision_probe=collisions,
                                        categories={cat:_metrics({k:v for k,v in q.items() if states[k]["category"]==cat},groups)
                                                    for cat in sorted({s["category"] for s in states.values()})},
                                        path=str(path.resolve()),sha256=sha256(path))
    def select(arms):
        entries=[(k,v) for k,v in scores["known"].items() if k.split(":")[0] in arms]
        return max(entries,key=lambda x:(x[1]["metrics"].get("agree",0),x[1]["metrics"].get("top_match",0),-int(x[0].split(":")[1])))[0]
    baseline=select(("C2-A",))
    candidate=select(("C2-B","C2-C"))
    _,truth=data["independent"]
    result=_paired_lower(predictions["independent"][candidate],predictions["independent"][baseline],truth)
    ref=scores["independent"][baseline]
    other=scores["independent"][candidate]
    gap_a=ref["collision_probe"].get("min_q_mae")
    gap_b=other["collision_probe"].get("min_q_mae")
    success=(gap_a is not None and gap_b is not None and other["collision_probe"]["n"]>=5 and
             result["mean_difference"]>=.10 and result["lower95"]>0 and gap_b<=.90*gap_a and
             other["metrics"].get("top_match",0)>=ref["metrics"].get("top_match",0))
    write(args.output/"scores.json",scores)
    write(args.output/"predictions.json",predictions)
    write(args.output/"gate.json",dict(pass_gate=success,baseline=baseline,candidate=candidate,
                                      baseline_checkpoint=ref["path"],candidate_checkpoint=other["path"],
                                      candidate_sha256=other["sha256"],paired_rank_gain=result,
                                      collision_mae_a=gap_a,collision_mae_candidate=gap_b,
                                      independent_collision_transitions=other["collision_probe"].get("n",0),
                                      criteria="gain >= .10; paired scenario bootstrap 95% lower bound > 0; >=5 collisions; "
                                               "collision terminal MAE improves >=10%; top matches do not decrease"))
    learning_curves(args.models,args.output)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="command",required=True)
    collect=sub.add_parser("traces")
    for key in ("a7ef77","diagnostic","sumo-binary","actor","exclude","datasets","frozen-net","output"):
        collect.add_argument("--"+key,type=Path,required=True)
    collect.add_argument("--workers",type=int,default=12)
    collect.add_argument("--smoke",action="store_true",help="Only test one fork per split; never valid for scoring")
    scoring=sub.add_parser("score")
    for key in ("traces","models","output"):
        scoring.add_argument("--"+key,type=Path,required=True)
    args=parser.parse_args()
    for key,value in vars(args).items():
        if isinstance(value,Path):
            setattr(args,key,value.resolve())
    (traces if args.command=="traces" else score)(args)


if __name__=="__main__":
    main()
