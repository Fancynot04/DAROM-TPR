"""Reuse all completed original forks while adding the route-wide recovery category."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import json
from pathlib import Path

from scripts import j2_c2_evaluate as c2
from scripts.j2_c3_recovery import extend
from scripts.j2_c3_validate import initialize
from src.j2_critic_pretrain import CONFIG
import torch


def from_rollout(state,label,draw,action,path):
    env = tick = entropy = 0.
    count = 0
    last = None
    alpha = float(torch.tensor(CONFIG.initial_alpha).log().exp())
    with (path/"rollout.jsonl").open() as f:
        header = json.loads(next(f))
        proof = header["fork"]
        if header["draw"]!=draw or header["policy"]!=0 or any(proof[k]!=state[k] for k in
                ("prestate_sha256","sumo_xml_sha256","sumo_rng_tags")):
            raise ValueError("Invalid preserved fork")
        for line in f:
            r=json.loads(line)
            if last or r["t"]!=count or (count==0 and any(abs(x-y)>1e-6 for x,y in zip(r["action"],action))):
                raise ValueError("Fork timing or executed action mismatch")
            env+=CONFIG.gamma**max(0,count-int(not r["advanced"]))*r["reward"]
            tick+=CONFIG.gamma**count*r["reward"]
            if r["logp"] is not None and r["advanced"]:
                entropy+=CONFIG.gamma**count*(-alpha*r["logp"])
            count+=int(r["advanced"])
            last=r["terminal"]
    if not last:
        raise ValueError("Original branch missing terminal receipt")
    return dict(id=state["id"],category=state["category"],scheme="dagger_sampled",label=label,draw=draw,
                long=action[0],lat=action[1],reason=last,steps=count,env_sac_clock=env,env_tick_clock=tick,
                entropy=entropy,soft=env+entropy,first_action_entropy_excluded=True,
                prestate_sha256=proof["prestate_sha256"],sumo_xml_sha256=proof["sumo_xml_sha256"],q={},path=str(path))


def resume(root, output, original, c2root):
    root,output,original,c2root=[p.resolve() for p in (root,output,original,c2root)]
    output.mkdir()
    for name in ("terminals.json","locked-models.json"):
        (output/name).symlink_to(root/name)
    cases=c2.read(root/"study/development.json")
    initial=c2.read(root/"states.json")
    actor=c2root/"source/models_experiments/j2-65ef0e-DAgger4/actor.pt"
    diag=original/"tmp/ai/a7ef77-diagnosis"
    with ProcessPoolExecutor(10,mp_context=get_context("spawn"),initializer=initialize,
                             initargs=(diag,root,Path("/usr/bin/sumo"),original,actor)) as pool:
        chosen=extend(pool,root,cases,initial,output)
        c2.write(output/"states.json",chosen)
        ref=c2.install_reference(diag)
        existing={p for s in (root/"rollouts").iterdir() for p in s.iterdir()}
        preserved={}
        work=[]
        folder=output/"rollouts"
        folder.mkdir()
        for s in chosen:
            for label,action in ref.candidates(s).items():
                for draw in range(16):
                    old=root/"rollouts"/s["id"]/f"dagger_sampled-{label}-{draw}"
                    if old in existing:
                        row=from_rollout(s,label,draw,action,old)
                        preserved[s["id"],label,draw]=row
                        existing.remove(old)
                    else:
                        work.append((s,"dagger_sampled",label,action,draw,s,folder))
        if existing or len(work)+len(preserved)!=3840:
            raise ValueError("Would discard or duplicate an original branch")
        for line in (root/"branches.jsonl").open():
            row=json.loads(line)
            rebuilt=preserved[row["id"],row["label"],row["draw"]]
            if any(row[k]!=rebuilt[k] for k in ("steps","reason","env_sac_clock","soft","entropy","env_tick_clock")):
                raise ValueError("Recomputed branch return differs from original")
        print("preserved",len(preserved),"new",len(work),flush=True)
        with (output/"branches.jsonl").open("x",buffering=1) as f:
            for row in preserved.values():
                f.write(json.dumps(row,allow_nan=False)+"\n")
            for row in pool.map(c2._branch,work):
                f.write(json.dumps(row,allow_nan=False)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("root","output","original","c2"):
        p.add_argument("--"+k,required=True,type=Path)
    a=p.parse_args()
    resume(a.root,a.output,a.original,a.c2)
