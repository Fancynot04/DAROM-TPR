"""Score the development-locked Critics with scenario-clustered paired intervals."""
import argparse
from collections import Counter, defaultdict
from itertools import combinations
import json
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from scripts.j2_c2_evaluate import _metrics, read, write
from scripts.j2_c3_select import predict
from scripts.j2_c3_train import MODES
from src.agents.j2_policy import J2TwinQ
from src.envs.j2_observation import TRAFFIC_SCALE
from src.experiment_tracking import sha256
from src.j2_checkpoint import read_checkpoint


def interval(values):
    x = np.array(values)
    return [float(x.mean()-2.13145*x.std(ddof=1)/4), float(x.mean()+2.13145*x.std(ddof=1)/4)]


def panel(root):
    states = {s["id"]: s for s in read(root / "states.json")}
    if len({s["case"]["route"] for s in states.values()}) != len(states):
        raise ValueError("Scenario routes overlap")
    raw = defaultdict(dict)
    with (root / "branches.jsonl").open() as f:
        for line in f:
            r = json.loads(line)
            s = states[r["id"]]
            key = r["id"], r["label"]
            if (any(s[k] != r[k] for k in ("prestate_sha256", "sumo_xml_sha256"))
                    or r["scheme"] != "dagger_sampled" or not r["first_action_entropy_excluded"]
                    or abs(r["soft"]-r["env_sac_clock"]-r["entropy"]) > 1e-7
                    or r["draw"] in raw[key]):
                raise ValueError("Invalid or duplicate branch")
            raw[key][r["draw"]] = r
    truth = defaultdict(dict)
    for (ident, label), draws in raw.items():
        if set(draws) != set(range(16)):
            raise ValueError("Incomplete paired draws")
        rows = [draws[i] for i in range(16)]
        actions = {(r["long"], r["lat"]) for r in rows}
        if len(actions) != 1:
            raise ValueError("Candidate changes across repetitions")
        soft = [r["soft"] for r in rows]
        truth[ident][label] = dict(action=list(actions.pop()), draws=soft, soft=mean(soft),
                                  ci95=interval(soft), terminals=dict(Counter(r["reason"] for r in rows)))
    if set(truth) != set(states) or any(len(opts) != 3 for opts in truth.values()):
        raise ValueError("Incomplete states or actions")
    return states, truth


def collision_errors(path, mode, rows):
    selected = [r for r in rows if r["outcome"] == "Collision"]
    if not selected:
        return {}
    model = J2TwinQ(mode).eval()
    model.load_state_dict(read_checkpoint(path)["critic"])
    tensors = [torch.tensor([r[k] for r in selected], dtype=torch.float32) for k in ("critic","action","observation")]
    with torch.no_grad():
        q = torch.minimum(*model(*tensors)).tolist()
    grouped = defaultdict(list)
    for r, v in zip(selected, q):
        grouped[r["seed"]].append(abs(v-r["reward"]))
    return dict(grouped)


def scalar_metrics(pred, truth):
    raw = _metrics(pred, truth)
    errors = [p["min_q"]-truth[i][label]["soft"] for i, opts in pred.items() for label,p in opts.items()]
    return dict(pair=raw.get("agree",0)/raw["pairs"], top=raw.get("top_match",0)/raw["top_n"] if raw.get("top_n",0) else None,
                rho=raw["mean_spearman"], mae=mean(map(abs,errors)), rmse=mean(v*v for v in errors)**.5,
                bias=mean(errors), heads=raw.get("q1_q2_disagree",0)/raw["pairs"])


def bootstrap(differences):
    a = np.asarray(differences, dtype=float)
    if not len(a):
        return None
    rng = np.random.default_rng(22641)
    draws = np.mean(rng.choice(a, (10000,len(a))), axis=1)
    return dict(n=len(a), delta=float(a.mean()), ci95=np.quantile(draws,[.025,.975]).tolist(),
                ci975=np.quantile(draws,[.0125,.9875]).tolist())


def matching(states, truth, predictions):
    # Match on observed fields and identical candidate actions only, before looking at returns or Q.
    scale = np.array((*TRAFFIC_SCALE,1,1,1,1,1))
    actor_scale = np.array((*TRAFFIC_SCALE,*([5]*40),20,1,1,1,1,1))
    pairs = defaultdict(list)
    for (i,s),(j,t) in combinations(states.items(), 2):
        same = [(a,b) for a,u in truth[i].items() for b,v in truth[j].items() if u["action"] == v["action"]]
        if not same:
            continue
        actor = (np.array(s["decision"]["actor"])-t["decision"]["actor"])/actor_scale
        live = (np.array(s["decision"]["critic"])-t["decision"]["critic"])/scale
        live_dist = float(np.sqrt(np.mean(live**2)))
        actor_dist = float(np.sqrt(np.mean(actor**2)))
        for key, near, far in (("similar_live",live_dist,actor_dist),("similar_actor",actor_dist,live_dist)):
            pairs[key].append((near,-far,i,j,same))
    result = {}
    for key, rows in pairs.items():
        closest = sorted(rows)[:max(1,len(rows)//10)]
        selected = sorted(closest,key=lambda r:(r[1],r[0]))
        used = set()
        examples = []
        for near, negative_far, i, j, actions in selected:
            if i in used or j in used:
                continue
            used.update((i,j))
            evidence = []
            for a,b in actions:
                d = np.array(truth[i][a]["draws"])-truth[j][b]["draws"]
                evidence.append(dict(action=truth[i][a]["action"],soft_delta=float(d.mean()),ci95=interval(d),
                                     q_delta={m:p[i][a]["min_q"]-p[j][b]["min_q"] for m,p in predictions.items()}))
            examples.append(dict(ids=[i,j],near=near,other_distance=-negative_far,actions=evidence))
            if len(examples)==3:
                break
        result[key]=examples
    return result


def score(validation, output):
    torch.set_num_threads(1)
    output.mkdir(parents=True,exist_ok=False)
    lock = read(validation/"locked-models.json")
    states, truth = panel(validation)
    terminal = read(validation/"terminals.json")
    predictions, scores, errors, state_metrics = {}, {}, {}, {}
    for mode in MODES:
        e = lock[mode]
        path = Path(e["path"])
        if e["sha256"] != sha256(path):
            raise ValueError("Development lock hash mismatch")
        predictions[mode], scores[mode] = predict(path,mode,e["step"],states,truth)
        errors[mode] = collision_errors(path, mode, terminal)
        each = errors[mode]
        scores[mode]["collision"] = dict(scenarios=len(each),transitions=sum(map(len,each.values())),
                mae=mean(x for v in each.values() for x in v) if each else None,
                scenario_mean_mae=mean(mean(v) for v in each.values()) if each else None)
        state_metrics[mode] = {i:scalar_metrics({i:p},truth) for i,p in predictions[mode].items()}
    diffs = {}
    for a,b in combinations(MODES,2):
        values = {}
        for metric in next(iter(state_metrics[a].values())):
            x,y = state_metrics[a],state_metrics[b]
            values[metric] = bootstrap([y[i][metric]-x[i][metric] for i in x if
                                        x[i][metric] is not None and y[i][metric] is not None])
        values["collision_scenario_mae"] = bootstrap([mean(errors[b][seed])-mean(v) for seed,v in errors[a].items()])
        diffs[f"{b}-{a}"] = values
    precision = {}
    for ident,opts in truth.items():
        precision[ident] = {}
        for a,b in combinations(opts,2):
            d = np.array(opts[a]["draws"])-opts[b]["draws"]
            precision[ident][a+"-"+b] = dict(delta=float(d.mean()),ci95=interval(d))
    write(output/"candidate-returns.json",truth)
    write(output/"paired-return-intervals.json",precision)
    write(output/"predictions.json",predictions)
    write(output/"per-scenario.json",state_metrics)
    write(output/"matched-examples.json",matching(states,truth,predictions))
    write(output/"results.json",dict(scores=scores,paired=diffs,lock=lock,coverage=dict(Counter(
        s["category"] for s in states.values()))))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cats = sorted({s["category"] for s in states.values()})
    fig, axes = plt.subplots(2,4,figsize=(15,7),layout="constrained",squeeze=False)
    for ax,cat in zip(axes.flat,cats):
        ident = min(i for i,s in states.items() if s["category"] == cat)
        opts = truth[ident]
        labels = sorted(opts,key=lambda k:opts[k]["action"])
        xs = range(len(labels))
        y = np.array([opts[k]["soft"] for k in labels])
        ax.errorbar(xs,y,yerr=y-[opts[k]["ci95"][0] for k in labels],fmt="ko",capsize=3,label="soft return (95%)")
        for m in MODES:
            ax.plot(xs,[predictions[m][ident][k]["min_q"] for k in labels],".-",label=m)
        ax.set_xticks(list(xs),labels,rotation=15)
        ax.set_title(f"{cat}\n{ident}",fontsize=9)
    axes.flat[0].legend(fontsize=7)
    fig.savefig(output/"candidate-values.png",dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--validation",required=True,type=Path)
    p.add_argument("--output",required=True,type=Path)
    args=p.parse_args()
    score(args.validation,args.output)
