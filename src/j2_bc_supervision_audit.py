"""Offline paired loss ablations on the immutable 466df1 dataset, without exporting a policy."""
import argparse
import json
from pathlib import Path

import torch
from src.agents.j2_policy import J2Actor
from src.j2_bc import dataset, objective, outputs, read_episode
from src.j2_lane_effectiveness import rows


def evaluate(actor, val, regions):
    obs, acc, bounds, cls, _, valid = val
    lon, _, predicted = outputs(actor, obs, bounds)
    _, raw_prob, raw = outputs(actor, obs, bounds.new_tensor([-5., 5.]).expand_as(bounds))
    illegal = torch.where(raw == 0, bounds[:, 0] > -5., (raw == 2) & (bounds[:, 1] < 5.))
    keep = valid & (cls == 1)
    mass = raw_prob[:, 0]*(bounds[:, 0] > -5.) + raw_prob[:, 2]*(bounds[:, 1] < 5.)
    def confusion(pred):
        return torch.bincount((3*cls+pred)[valid], minlength=9).reshape(3,3).tolist()
    return dict(mapped=confusion(predicted), raw=confusion(raw), raw_illegal=int(illegal[valid].sum()),
                mean_illegal_tail_on_keep=float(mass[keep].mean()),
                longitudinal={k:dict(n=int(mask.sum()), mae_mps2=float((lon-acc)[mask].abs().mean()*5)
                                     if mask.any() else None) for k,mask in regions.items()})


def run(train_paths, val_path):
    seen=set()
    train, _ = dataset(train_paths, "train", seen)
    val, _ = dataset([val_path], "val", seen)
    _, records = read_episode(val_path, "val")
    folder, = (val_path / "driving").glob("episode-*")
    frames = rows(folder, "trajectory")[:len(records)]
    regions=dict(braking=val[1] <= -.4, merge_prepare=torch.tensor([
        f["ego"]["lane_id"]=="E75_0" and f["control"]["physical_phase"]=="idle" for f in frames]),
        moving=torch.tensor([f["control"]["physical_phase"]=="moving" for f in frames]))
    results=[]
    for domain in ("mapped", "raw"):
        for weight in (5., 1.):
            torch.manual_seed(42)
            actor=J2Actor("A")
            torch.nn.init.zeros_(actor.shared.log_std.weight)
            torch.nn.init.constant_(actor.shared.log_std.bias, -1.)
            actor.shared.log_std.requires_grad_(False)
            opt=torch.optim.Adam((p for p in actor.parameters() if p.requires_grad), lr=.0003)
            for _ in range(8):
                for ids in torch.randperm(len(train[0])).split(128):
                    data=[x[ids] for x in train]
                    if domain=="raw":
                        data[2]=data[2].new_tensor([-5.,5.]).expand_as(data[2])
                    opt.zero_grad()
                    loss,_,_=objective(actor,data,weight,1.)
                    loss.backward()
                    opt.step()
            with torch.no_grad():
                results.append(dict(domain=domain,lc_weight=weight,**evaluate(actor,val,regions)))
    return results


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train", nargs="+", type=Path, required=True)
    p.add_argument("--val",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    torch.set_num_threads(1)
    with args.output.open("x") as stream:
        json.dump(run(args.train,args.val),stream,indent=2)
