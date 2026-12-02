"""Validate episode-aligned rule demonstrations and fit an existing J2 actor."""
import argparse
import gzip
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from src.agents.j2_policy import ACTION_SCALE, J2Actor
from src.envs.control import parse_action
from src.envs.j2_observation import ACTOR_DIM, TRAFFIC_DIM, HISTORY_END
from src.j2_bc_expert import EXPERTS, contract
from src.j2_checkpoint import network_layout
from src.experiment_tracking import sha256

FORMAT = "j2_bc_actor_v1"


def read_episode(path, split, expert="v1"):
    label, rules, _ = EXPERTS[expert]
    meta = json.loads((path / "summary.json").read_text())
    seed = meta["seed"]
    if (meta["split"] != split or meta["controller"] != label or meta["expert"] != rules
            or meta["bc_contract"] != contract() or meta["runtime"]["version"] != "SUMO 1.18.0"
            or meta["runtime"]["seed"] != seed or 22001 <= seed <= 22050 or split not in ("train", "val")):
        raise ValueError(f"Incompatible or reserved episode {path}")
    history = np.zeros((20, 2))
    records = []
    with gzip.open(path / "samples.jsonl.gz", "rt") as stream:
        for step, line in enumerate(stream):
            r = json.loads(line)
            obs = np.asarray(r["obs_actor"])
            a = r["mapped_request"]
            f = r["feedback"]
            intent = f["intent"]
            trace = f["trace"]
            mask = step % 5 == 0
            age = int(obs[HISTORY_END])
            expected = history.copy()
            expected[min(age, 20):] = 0
            accel, direction = r["raw_request"]
            lo, hi = r["bounds"]
            expected_lat = (hi if direction > 0 else lo if direction < 0 else 0.) if mask else 0.
            if not (r["step"] == step and r["seed"] == seed and r["episode_id"] == f"{split}-{seed}"
                    and r["label_source"] == label and r["terminal_reason"] == meta["terminal_reason"]
                    and obs.shape == (ACTOR_DIM,) and np.isfinite(obs).all() and age == obs[HISTORY_END] >= 0
                    and np.array_equal(obs[TRAFFIC_DIM:HISTORY_END].reshape(20, 2), expected)
                    and mask == r["lateral_mask"] == intent["lateral_decision_due"]
                    and step == intent["active_step"] and abs(intent["time"] - r["time"]) < 1e-6
                    and abs(f["time"] - r["time"] - .1) < 1e-6
                    and (step == 0 or abs(r["time"] - records[-1]["feedback"]["time"]) < 1e-6)
                    and direction in (-1, 0, 1) and np.allclose(a, [np.clip(accel, -5, 5), expected_lat])
                    and a == intent["raw_action"] and trace["requested_acceleration_mps2"] == a[0]
                    and parse_action(a)[1] == intent["actor_direction"]
                    and (r["lateral_class"] == parse_action(a)[1] if mask and r["lat_valid"]
                         else r["lateral_class"] is None and not r["lat_valid"])
                    and trace["lane_request_duration_s"] == (4. if intent["request_id"] else None)):
                raise ValueError(f"Invalid observation, label or feedback at {path} step {step}")
            history[1:] = history[:-1].copy()
            history[0] = a
            if type(r["lon_valid"]) is not bool or type(r["lat_valid"]) is not bool:
                raise ValueError(f"Invalid validity flags at {path} step {step}")
            records.append(r)
    if not records or len(records) != meta["episode_steps"] or meta["terminal_reason"] == "Budget Cutoff":
        raise ValueError(f"Incomplete episode {path}")
    return meta, records


def dataset(paths, split, seen, expert="v1", *, event_groups=None):
    episodes, cases = [], []
    for path in paths:
        m, records = read_episode(path, split, expert)
        if event_groups is not None:
            from src.j2_bc_events import decision_groups
            event_groups.extend(decision_groups(records))
        route = m["runtime"]["input_route_sha256"]
        if route in seen or m["seed"] in seen:
            raise ValueError(f"Repeated route or traffic seed {path}")
        seen.update((route, m["seed"]))
        cases.append(dict(seed=m["seed"], route=route, frames=len(records), completed_events=m["completed_events"],
                          submitted_requests=m["counts"].get("submitted", 0),
                          physical_starts=m["counts"].get("physical_started", 0),
                          samples_sha256=sha256(path / "samples.jsonl.gz"), path=str(path)))

        def tensor(key, dtype):
            return torch.tensor([r[key] for r in records], dtype=dtype)

        classes = torch.tensor([r["lateral_class"] + 1 if r["lat_valid"] else 1 for r in records])
        episodes.append((tensor("obs_actor", torch.float32), tensor("mapped_request", torch.float32)[:, 0] / ACTION_SCALE,
                         tensor("bounds", torch.float32), classes, tensor("lon_valid", torch.bool), tensor("lat_valid", torch.bool)))
    data = tuple(torch.cat(column) for column in zip(*episodes))
    return data, dict(cases=cases, valid_classes={i: int(((data[3] == i + 1) & data[-1]).sum()) for i in (-1, 0, 1)},
                      valid_longitudinal=int(data[-2].sum()))


def distribution_parameters(actor, obs):
    features = actor.encoder(obs)
    if actor.variant == "A":
        hidden = actor.shared.mlp(features)
        lon, lat = actor.shared.mean(hidden).unbind(-1)
        log_std = actor.shared.log_std(hidden)[:, 1]
    else:
        lon = actor.longitudinal.mean(actor.longitudinal.mlp(features))[:, 0]
        hidden = actor.lateral.mlp(features)
        lat = actor.lateral.mean(hidden)[:, 0]
        log_std = actor.lateral.log_std(hidden)[:, 0]
    scale = log_std.clamp(-20., 2.).exp()
    return lon, lat, scale


def outputs(actor, obs, bounds):
    lon, lat, scale = distribution_parameters(actor, obs)
    # First-Legal preserves the full scale only on allowed sides. The other side
    # lies entirely inside KEEP, so that tail contributes exactly zero LC mass.
    edge = math.atanh(1 / 3)
    zright, zleft = (-edge - lat.double()) / scale, (lat.double() - edge) / scale
    right = torch.special.ndtr(zright) * (bounds[:, 0] == -ACTION_SCALE)
    left = torch.special.ndtr(zleft) * (bounds[:, 1] == ACTION_SCALE)
    probabilities = torch.stack((right, (1-right-left).clamp_min(0.), left), 1)
    mapped = lat.tanh() * torch.where(lat >= 0, bounds[:, 1], -bounds[:, 0])
    predicted = (mapped >= ACTION_SCALE/3).long() - (mapped < -ACTION_SCALE/3).long() + 1
    return lon.tanh(), probabilities, predicted


def loss_inputs(data, domain):
    if domain == "mapped":
        return data
    obs, acc, bounds, cls, lon_valid, lat_valid = data
    raw_bounds = bounds.new_tensor([-ACTION_SCALE, ACTION_SCALE]).expand_as(bounds)
    return obs, acc, raw_bounds, cls, lon_valid, lat_valid


def longitudinal_loss(lon, acc, valid, brake_weight):
    huber = F.smooth_l1_loss(lon, acc, reduction="none")
    huber = huber * torch.where(acc <= -2. / ACTION_SCALE, brake_weight, 1.)
    return huber[valid].sum() / valid.sum().clamp_min(1)


def lateral_loss(probs, cls, valid, weight):
    nll = -probs.gather(1, cls[:, None]).flatten().clamp_min(1e-15).log()
    return (nll * torch.where(cls == 1, 1., weight))[valid].sum() / valid.sum().clamp_min(1)


def objective(actor, data, weight, lam, brake_weight=1.):
    obs, acc, bounds, cls, lon_valid, lat_valid = data
    lon, probs, pred = outputs(actor, obs, bounds)
    loss = longitudinal_loss(lon, acc, lon_valid, brake_weight) + lam * lateral_loss(probs, cls, lat_valid, weight)
    return loss, lon, pred


def independent_objective(actor, longitudinal, lateral, weight, lam, brake_weight):
    obs, acc, _, _, valid, _ = longitudinal
    mu, _, _ = distribution_parameters(actor, obs)
    loss = longitudinal_loss(mu.tanh(), acc, valid, brake_weight)
    obs, _, bounds, cls, _, decisions = loss_inputs(lateral, "raw")
    if not cls.numel():
        return loss
    _, probabilities, _ = outputs(actor, obs, bounds)
    return loss + lam * lateral_loss(probabilities, cls, decisions, weight)


def braking_metrics(prediction, target, valid):
    """Errors in m/s²; positive-command rates use only the specified deceleration targets."""
    def stats(mask):
        n = int(mask.sum())
        if not n:
            return dict(n=0, mae_mps2=None, positive=0, positive_rate=None)
        positive = int((prediction[mask] > 0).sum())
        return dict(n=n, mae_mps2=float((prediction-target)[mask].abs().mean()*ACTION_SCALE),
                    positive=positive, positive_rate=positive/n)

    critical = target <= -2. / ACTION_SCALE
    return dict(normal=stats(valid & ~critical), critical=stats(valid & critical),
                decel=stats(valid & (target < 0)))


def architecture(variant):
    layout = network_layout(variant)
    return {k: layout[k] for k in ("encoder", "policy_heads")}


def load_actor(path):
    state = torch.load(path, weights_only=True, map_location="cpu")
    return actor_from_state(state), state


def actor_from_state(state):
    if state["format"] != FORMAT or state["contract"] != contract():
        raise ValueError("Incompatible BC actor contract")
    if state["architecture"] != architecture(state["variant"]):
        raise ValueError("Incompatible BC architecture")
    actor = J2Actor(state["variant"])
    actor.load_state_dict(state["actor"], strict=True)
    return actor.eval()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("validate", "train"))
    p.add_argument("--train", type=Path, nargs="+", required=True)
    p.add_argument("--val", type=Path, nargs="*", default=[])
    p.add_argument("--output", type=Path)
    p.add_argument("--expert", choices=EXPERTS, default="v1")
    p.add_argument("--loss-domain", choices=("mapped", "raw"), default="mapped")
    p.add_argument("--variant", choices=("A", "B"), default="A")
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--lc-weight", type=float, default=5.)
    p.add_argument("--event-balanced", action="store_true", help="Natural longitudinal and event-sampled raw lateral batches")
    p.add_argument("--brake-weight", type=float, default=1.)
    p.add_argument("--lambda-lat", type=float, default=1.)
    a = p.parse_args()
    seen = set()
    if a.event_balanced and (a.expert != "v2" or a.loss_domain != "raw"):
        p.error("Event-balanced imitation requires V2 demonstrations and raw supervision")
    groups = [] if a.event_balanced else None
    train, tm = dataset(a.train, "train", seen, a.expert, event_groups=groups)
    val, vm = dataset(a.val, "val", seen, a.expert) if a.val else (None, None)
    if a.mode == "validate":
        print(json.dumps(dict(train=tm, val=vm)))
        return
    if not all(map(math.isfinite, (a.lc_weight, a.lambda_lat, a.brake_weight))) or val is None or a.output is None or min(a.epochs, a.batch_size, a.lc_weight, a.brake_weight) <= 0 or a.lambda_lat < 0:
        p.error("Training requires validation, output and valid hyperparameters")
    a.output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(a.seed)
    torch.set_num_threads(1)
    actor = J2Actor(a.variant)
    # A fixed latent sigma prevents unsupervised longitudinal variance drift and
    # collapse of the rare lateral tails. SAC can later unfreeze both heads.
    for module in actor.modules():
        if hasattr(module, "log_std"):
            torch.nn.init.zeros_(module.log_std.weight)
            torch.nn.init.constant_(module.log_std.bias, -1.)
            module.log_std.requires_grad_(False)
    opt = torch.optim.Adam((p for p in actor.parameters() if p.requires_grad), lr=.0003)
    history = []
    if groups is not None:
        from collections import Counter
        from src.j2_bc_events import EVENT_MIX, sampling_weights
        weights = sampling_weights(groups)
        tm["event_sampling"] = dict(mixture=EVENT_MIX, counts=dict(Counter(g[0] for g in groups if g)),
                                    lateral_draws_per_epoch=int(train[-1].sum()))
        lon_rng = torch.Generator().manual_seed(a.seed)
        lat_rng = torch.Generator().manual_seed(a.seed+1)
    for epoch in range(a.epochs):
        total_objective = 0.
        batches = 0
        natural = torch.randperm(len(train[0]), generator=lon_rng if groups is not None else None).split(a.batch_size)
        if groups is not None:
            draws = torch.multinomial(weights, int(train[-1].sum()), replacement=True, generator=lat_rng)
            lateral_batches = draws.tensor_split(len(natural))
        for step, indices in enumerate(natural):
            opt.zero_grad()
            batch = [v[indices] for v in train]
            if groups is None:
                loss, _, _ = objective(actor, loss_inputs(batch, a.loss_domain), a.lc_weight, a.lambda_lat, a.brake_weight)
            else:
                lateral = [v[lateral_batches[step]] for v in train]
                loss = independent_objective(actor, batch, lateral, a.lc_weight, a.lambda_lat, a.brake_weight)
            if not torch.isfinite(loss):
                raise ValueError("Non-finite BC loss")
            total_objective += float(loss.detach())
            batches += 1
            loss.backward()
            opt.step()
        with torch.no_grad():
            loss, lon, supervised_pred = objective(actor, loss_inputs(val, a.loss_domain),
                                                  a.lc_weight, a.lambda_lat, a.brake_weight)
            pred = supervised_pred
            if a.loss_domain == "raw":
                _, _, pred = outputs(actor, val[0], val[2])
            brake_metrics = braking_metrics(lon, val[1], val[-2])
            mask = val[-1]
            confusion = torch.bincount((3*val[3]+pred)[mask], minlength=9).reshape(3,3)
            history.append(dict(epoch=epoch+1, train_mean_batch_loss=total_objective/batches, val_loss=float(loss), classes=["right", "keep", "left"],
                                braking=brake_metrics, val_loss_domain=a.loss_domain,
                                supervised_confusion_true_by_pred=torch.bincount(
                                    (3*val[3]+supervised_pred)[mask], minlength=9).reshape(3,3).tolist(),
                                confusion_true_by_pred=confusion.tolist(),
                                mae_mps2=float((lon-val[1])[val[-2]].abs().mean()*ACTION_SCALE)))
    path = a.output / "actor.pt"
    state = dict(format=FORMAT, actor=actor.state_dict(), variant=a.variant, contract=contract(),
                 architecture=architecture(a.variant),
                 fit_seeds=sorted(i for i in seen if isinstance(i, int)),
                 fit_routes=sorted(i for i in seen if isinstance(i, str)), latent_log_std=-1.)
    torch.save(state, path)
    restored, _ = load_actor(path)
    with torch.no_grad():
        inputs = val[0][:128], val[-1][:128]
        torch.testing.assert_close(actor(*inputs, deterministic=True).action,
                                   restored(*inputs, deterministic=True).action, rtol=0, atol=0)
    report = dict(train=tm, val=vm, history=history, checkpoint_sha256=sha256(path), learning_rate=.0003,
                  config={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items() if k not in ("train","val")})
    (a.output / "fit.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
