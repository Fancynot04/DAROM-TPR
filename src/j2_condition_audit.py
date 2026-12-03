"""Measure conditional Actor responses on a reproducible uniform sample of a training Replay."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from src.agents.j2_policy import ACTION_SCALE, CONDITIONAL_VARIANTS, J2Actor, J2TwinQ, lateral_condition
from src.j2_checkpoint import read_checkpoint
from src.j2_first_legal import ACTION_VERSION


def audit(state, count, seed):
    variant = state["variant"]
    if variant not in CONDITIONAL_VARIANTS or state["action_version"] != ACTION_VERSION or "replay" not in state:
        raise ValueError("Expected a First-Legal conditional training snapshot with Replay")
    actor = J2Actor(variant).eval()
    actor.load_state_dict(state["actor"])
    critic = J2TwinQ(state.get("critic_mode", "live")).eval()
    critic.load_state_dict(state["critic"])
    replay = state["replay"]
    size = replay["size"]
    if size < 1 or count < 1:
        raise ValueError("Expected a nonempty Replay and positive sample count")
    indices = np.random.default_rng(seed).choice(size, min(count, size), replace=False)
    data = replay["data"]
    obs, live, due, bounds = (data[key][indices] for key in ("actor_obs", "critic_obs", "lateral_mask", "bounds"))
    active = due & (bounds[:, 0] < bounds[:, 1])
    # Compute partials in mapped coordinates with the same reparameterized longitudinal noise.
    # Hooks capture the actual condition before the first longitudinal layer.
    inputs = []
    handle = actor.longitudinal.register_forward_pre_hook(lambda _, args: inputs.append(args[0]))
    try:
        torch.manual_seed(seed)
        sample = actor(obs, due, bounds=bounds)
    finally:
        handle.remove()
    lon, lat = sample.action.unbind(1)
    direct_lat = lat.detach().requires_grad_(True)
    direct = critic(live, torch.stack((lon.detach(), direct_lat), 1), obs)
    indirect = critic(live, torch.stack((lon, lat.detach()), 1), obs)
    d_direct = torch.autograd.grad(torch.minimum(*direct).sum(), direct_lat)[0]
    d_indirect = torch.autograd.grad(torch.minimum(*indirect).sum(), inputs[0], retain_graph=True)[0][:, -1]
    d_entropy = torch.autograd.grad(sample.log_prob_by_dim[:, 0].sum(), inputs[0])[0][:, -1]
    derivative = active.to(lon.dtype) / ACTION_SCALE if variant == "C-full" else torch.zeros_like(lon)
    with torch.no_grad():
        h = actor.encoder(obs)
        hidden = actor.lateral.mlp(h)
        mu = actor.lateral.mean(hidden)[:, 0].double()
        sigma = actor.lateral.log_std(hidden)[:, 0].clamp(-20., 2.).double().exp()
        # Only the permitted half-axis can cross the hard threshold. erfc retains rare tail mass.
        edge = np.arctanh(1 / 3)
        left = torch.where(active & (bounds[:, 1] == ACTION_SCALE),
                           .5 * torch.erfc((edge - mu) / (np.sqrt(2) * sigma)), 0.)
        right = torch.where(active & (bounds[:, 0] == -ACTION_SCALE),
                            .5 * torch.erfc((edge + mu) / (np.sqrt(2) * sigma)), 0.)
        scan = {}
        for x in (-5., -1., 0., 1., 5.):
            valid = active & (bounds[:, 0] <= x) & (bounds[:, 1] >= x)
            c = lateral_condition(obs, active, torch.full_like(lon, x), variant)
            hidden = actor.longitudinal.mlp(torch.cat((h, c), 1))
            scan[x] = (valid, actor.longitudinal.mean(hidden)[:, 0],
                       actor.longitudinal.log_std(hidden)[:, 0].clamp(-20., 2.))
    for i, slot in enumerate(indices):
        yield dict(slot=int(slot), context=obs[i, -5:].tolist(), due=bool(due[i]), active=bool(active[i]),
                   bounds=bounds[i].tolist(), proposal=float(sample.raw_action[i, 1].detach()),
                   mapped=float(lat[i].detach()), current_channel=float(inputs[0][i, -1].detach()),
                   p_left=float(left[i]), p_right=float(right[i]), p_keep=float(1 - left[i] - right[i]),
                   d_min_q_d_mapped_direct=float(d_direct[i]) if active[i] else None,
                   d_min_q_d_mapped_via_lon=float((d_indirect * derivative)[i]),
                   d_lon_logp_d_mapped=float((d_entropy * derivative)[i]),
                   lon_latent_at_fixed_mapped={str(x): [float(m[i]), float(s[i])] for x, (valid, m, s) in scan.items()
                                              if valid[i]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--count", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    torch.set_num_threads(1)
    state = read_checkpoint(args.checkpoint)
    with args.output.open("x") as stream:
        for row in audit(state, args.count, args.seed):
            stream.write(json.dumps(row, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
