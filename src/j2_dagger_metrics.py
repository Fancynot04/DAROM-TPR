"""Low-speed closed-loop outcomes and independent-state label conflicts for the J2 DAgger study."""
from collections import Counter
from pathlib import Path

import torch

from src.envs.j2_observation import TRAFFIC_SCALE
from src.j2_bc_closed_loop import episode_metrics
from src.j2_dagger_data import stream


def recovery_events(frames):
    """Each E75_0 excursion below 1 m/s can recover after 1 s sustained at >=5 m/s within 10 s."""
    start = None
    fast = 0
    events = []
    last_lane = None
    for frame in frames:
        ego = frame["ego"]
        if ego is None:
            continue
        last_lane = ego["lane_id"]
        if start is None and last_lane == "E75_0" and ego["speed_mps"] < 1.:
            start = frame["time"]
            fast = 0
        if start is not None:
            fast = fast+1 if ego["speed_mps"] >= 5. else 0
            if fast == 10:
                events.append(dict(start=start,finish=frame["time"],success=frame["time"]-start<=10.+1e-6))
                start = None
    if start is not None:
        events.append(dict(start=start,finish=None,success=False))
    return events,last_lane


def closed_loop(path, geometry):
    path=Path(path)
    row=episode_metrics(path,geometry)
    traj,=(path/"driving").glob("episode-*/trajectory.jsonl.gz")
    events,lane=recovery_events(stream(traj))
    return dict(**row, last_lane=lane, ramp_stall=row["reason"]=="Stalled" and lane=="E75_0",
                recovery_opportunities=len(events),recoveries=sum(e["success"] for e in events), recovery_events=events)


def conflicts(train,val):
    """Nearest independent demonstrations in normalized 139-D input at the same physical/live request and cycle."""
    scale=torch.tensor([*TRAFFIC_SCALE,*([5.]*40),20.,*([1.]*5)])
    def subset(d):
        mask=d["lon"] & d["prepare"] & d["low"] & ((d["acc"]>=.2)|(d["acc"]<=0))
        return {k:d[k][mask] for k in ("obs","seed","step","acc")}
    a,b=subset(train),subset(val)
    if set(a["seed"].tolist()) & set(b["seed"].tolist()):
        raise ValueError("Nearest-state diagnostic requires disjoint episodes")
    rows=[]
    for control in b["obs"][:,-3:].unique(dim=0):
        ia=(a["obs"][:,-3:]==control).all(1).nonzero().flatten()
        ib=(b["obs"][:,-3:]==control).all(1).nonzero().flatten()
        if not len(ia):
            continue
        u=a["obs"][ia].float()/scale
        for idx in ib.split(128):
            v=b["obs"][idx].float()/scale
            distance,near=torch.cdist(v,u).min(dim=1)
            for j,k,dist in zip(idx.tolist(),ia[near].tolist(),distance.tolist()):
                x,y=float(a["acc"][k]*5),float(b["acc"][j]*5)
                rows.append(dict(seed=int(b["seed"][j]),step=int(b["step"][j]),val_acc=y,
                    near_seed=int(a["seed"][k]),near_step=int(a["step"][k]),near_acc=x,
                    rms=dist/139**.5,max_abs=float(((a["obs"][k]-b["obs"][j])/scale).abs().max()),
                    opposite=(x>0)!=(y>0)))
    return dict(candidate_train=len(a["seed"]),candidate_validation=len(b["seed"]),matched=len(rows),
                thresholds={str(t):dict(n=sum(r["rms"]<=t for r in rows),
                    opposite=sum(r["rms"]<=t and r["opposite"] for r in rows)) for t in (.02,.05,.1)},
                closest_conflicts=sorted((r for r in rows if r["opposite"]),key=lambda r:r["rms"])[:10])
