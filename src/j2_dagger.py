"""Prepare, fine-tune and evaluate actor-only DAgger policies on disjoint episode manifests."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from src.experiment_tracking import sha256
from src.j2_bc import load_actor, outputs, lateral_loss
from src.j2_dagger_data import FIELDS, STRATA, pack_episode, reserved


def write(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)


def coverage(data):
    valid = data["lon"]
    return dict(frames=len(valid), usable_lon=int(valid.sum()), usable_lat=int(data["lat"].sum()),
                strata={k:int(((data["stratum"]==i)&valid).sum()) for i,k in enumerate(STRATA)},
                low_recovery=int((valid & data["low"] & (data["acc"]>=.2)).sum()),
                low_wait=int((valid & data["low"] & (data["acc"]<=0)).sum()),
                merge_preparation=int((valid & data["prepare"]).sum()), post_merge=int((valid & data["postmerge"]).sum()),
                critical=int((valid & (data["acc"]<=-.4)).sum()), hazard=int((valid & data["hazard"]).sum()),
                legal_opportunity=int(data["opportunity"].sum()), missed_opportunity=int(data["missed"].sum()),
                coupled=int((valid & data["coupled"]).sum()),
                valid_rkl=[int((data["lat"] & (data["cls"]==i)).sum()) for i in range(3)])


def prepare(manifest, out):
    spec=json.loads(manifest.read_text())
    seen_seeds,seen_routes=set(),set()
    out.mkdir(parents=True,exist_ok=False)
    plans=spec["episodes"]
    for e in plans:
        if (e["seed"] in seen_seeds or e["route"] in seen_routes or reserved(e["seed"])
                or e["seed"] in spec["excluded_seeds"] or e["role"] not in ("train","val")
                or e["source"] not in ("expert","student")):
            raise ValueError(f"Data leakage or invalid role for {e}")
        seen_seeds.add(e["seed"])
        seen_routes.add(e["route"])
    report=dict(manifest_sha256=sha256(manifest),groups={})
    for source in ("expert","student"):
        for role in ("train","val"):
            parts,episodes=[],[]
            for e in plans:
                if (e["source"],e["role"]) != (source,role):
                    continue
                path=Path(e["path"])
                raw=path/("samples.jsonl.gz" if source=="expert" else "diagnostic.jsonl.gz")
                if sha256(raw)!=e["samples_sha256"]:
                    raise ValueError(f"Source hash mismatch for {path}")
                joined=out/f"query-{e['seed']}.jsonl.gz" if source=="student" else None
                data,meta=pack_episode(path,role,source,expected_seed=e["seed"],expected_route=e["route"],
                                       checkpoint_sha=e.get("checkpoint_sha256"),output=joined)
                parts.append(data)
                episodes.append(dict(**meta,source_path=str(path),samples_sha256=e["samples_sha256"]))
            if not parts:
                raise ValueError(f"Missing {source} {role} episodes")
            data={k:np.concatenate([p[k] for p in parts]) for k in FIELDS}
            name=source+'-'+role
            path=out/(name+'.npz')
            np.savez_compressed(path,**data)
            report["groups"][name]=dict(coverage=coverage(data),episodes=episodes,sha256=sha256(path))
    write(out/'manifest.json',report)


def load_data(root, groups):
    spec=json.loads((root/'manifest.json').read_text())["groups"]
    datasets=[]
    for name in groups:
        path=root/(name+'.npz')
        if sha256(path)!=spec[name]["sha256"]:
            raise ValueError(f"Invalid data hash {name}")
        with np.load(path,allow_pickle=False) as data:
            datasets.append({k:torch.from_numpy(data[k]) for k in FIELDS})
    return {k:torch.cat([d[k] for d in datasets]) for k in FIELDS}


def stratum_weights(data):
    """Equal mass per available category, then per contiguous episode-specific block."""
    keys=list(zip(data["seed"].tolist(),data["block"].tolist(),data["stratum"].tolist()))
    eligible=(data["lon"] & ~data["coupled"]).tolist()
    counts=Counter(k for k,valid in zip(keys,eligible) if valid)
    blocks=Counter(k[-1] for k in counts)
    return torch.tensor([1./(blocks[k[-1]]*counts[k]) if v else 0. for k,v in zip(keys,eligible)],dtype=torch.double)


def predict(actor, data, mapped=False):
    chunks=[]
    for start in range(0,len(data["obs"]),2048):
        obs=data["obs"][start:start+2048].float()
        bounds=data["bounds"][start:start+2048].float()
        if not mapped:
            bounds=obs.new_tensor([-5.,5.]).expand_as(bounds)
        lon,_,classes=outputs(actor,obs,bounds)
        chunks.append((lon,classes))
    return tuple(torch.cat(x) for x in zip(*chunks))


@torch.inference_mode()
def evaluate(actor,data):
    lon,pred=predict(actor,data)
    _,mapped=predict(actor,data,mapped=True)
    y=data["acc"].float()
    valid=data["lon"]
    masks=dict(ordinary=data["stratum"]==0, noncritical=y>-.4, critical=y<=-.4, decel=y<0,
               recovery=data["low"]&(y>=.2),wait=data["low"]&(y<=0),prepare=data["prepare"],
               postmerge=data["postmerge"],coupled=data["coupled"])
    stats={}
    for name,mask in masks.items():
        mask=mask & valid
        n=int(mask.sum())
        stats[name]=dict(n=n,mae=float((lon[mask]-y[mask]).abs().mean()*5) if n else None,
                         positive=int((lon[mask]>0).sum()),nonpositive=int((lon[mask]<=0).sum()))
    lat=data["lat"]
    cm=torch.bincount((data["cls"]*3+pred)[lat],minlength=9).reshape(3,3)
    stats.update(confusion=cm.tolist(),illegal=int(((pred!=mapped)&lat).sum()),valid_lat=int(lat.sum()))
    return stats


def train(data_root, init, out, *, include_student, brake_weight, seed=42, updates=2400):
    if updates<1 or brake_weight<=0:
        raise ValueError("Invalid update budget or Huber weight")
    out.mkdir(parents=True,exist_ok=False)
    groups=["expert-train"]+(["student-train"] if include_student else [])
    d=load_data(data_root,groups)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    actor,state=load_actor(init)
    if actor.variant!="A" or state["latent_log_std"]!=-1.:
        raise ValueError("Expected A Actor with fixed latent log_std")
    actor.train()
    actor.shared.log_std.requires_grad_(False)
    opt=torch.optim.Adam((p for p in actor.parameters() if p.requires_grad),lr=.0003)
    g=torch.Generator().manual_seed(seed)
    h=torch.Generator().manual_seed(seed+1)
    weights=stratum_weights(d)
    stratified=torch.multinomial(weights,updates*64,replacement=True,generator=h).reshape(updates,64)
    n=len(d["acc"])
    for step in range(updates):
        # 192 natural joint examples preserve conditional actions. 64 additional longitudinal
        # examples use the same strata for every arm and never decouple a joint request.
        joint=torch.randint(n,(192,),generator=g)
        ids=torch.cat((joint,stratified[step]))
        obs=d["obs"][ids].float()
        b=obs.new_tensor([-5.,5.]).expand(len(ids),2)
        lon,prob,_=outputs(actor,obs,b)
        y=d["acc"][ids].float()
        valid=d["lon"][ids]
        huber=F.smooth_l1_loss(lon,y,reduction="none") * torch.where(y<=-.4,float(brake_weight),1.)
        loss=huber[valid].sum()/valid.sum().clamp_min(1) + lateral_loss(prob[:len(joint)],d["cls"][joint],d["lat"][joint],5.)
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite imitation loss")
        opt.zero_grad()
        loss.backward()
        opt.step()
    meta=json.loads((data_root/'manifest.json').read_text())
    episodes=[e for group in groups for e in meta["groups"][group]["episodes"]]
    actor.eval()
    state=dict(state,actor=actor.state_dict(),fit_seeds=sorted(set(state["fit_seeds"])|{e["seed"] for e in episodes}),
               fit_routes=sorted(set(state["fit_routes"])|{e["route"] for e in episodes}),
               dagger=dict(parent_sha256=sha256(init),data_manifest_sha256=sha256(data_root/'manifest.json'),
                           groups=groups,updates=updates,seed=seed,lr=.0003,batch=256,joint=192,stratified_lon=64,
                           brake_weight=brake_weight,lat_weight=5,lat_domain="raw"))
    target=out/'actor.pt'
    torch.save(state,target)
    loaded,_=load_actor(target)
    with torch.inference_mode():
        obs=d["obs"][:256].float()
        mask=d["step"][:256]%5==0
        torch.testing.assert_close(actor(obs,mask,deterministic=True).action,loaded(obs,mask,deterministic=True).action,atol=0,rtol=0)
    write(out/'fit.json',dict(**state["dagger"],checkpoint_sha256=sha256(target)))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    commands=parser.add_subparsers(dest="mode",required=True)
    prep=commands.add_parser("prepare")
    prep.add_argument("--manifest",type=Path,required=True)
    prep.add_argument("--output",type=Path,required=True)
    fit=commands.add_parser("train")
    fit.add_argument("--data",type=Path,required=True)
    fit.add_argument("--init",type=Path,required=True)
    fit.add_argument("--output",type=Path,required=True)
    fit.add_argument("--include-student",action="store_true")
    fit.add_argument("--brake-weight",type=float,choices=(1.,4.),required=True)
    fit.add_argument("--updates",type=int,default=2400)
    args=parser.parse_args()
    if args.mode=="prepare":
        prepare(args.manifest,args.output)
    else:
        train(args.data,args.init,args.output,include_student=args.include_student,brake_weight=args.brake_weight,updates=args.updates)
