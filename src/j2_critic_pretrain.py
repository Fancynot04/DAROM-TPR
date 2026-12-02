"""Fixed-Replay J2 Critic pretraining with an immutable DAgger-4 policy."""

import argparse
from collections import Counter
import json
from math import isfinite
from pathlib import Path

import numpy as np
import torch

from src.agents.j2_sac import J2SAC, J2SACConfig
from src.envs.j2_common import VERSION
from src.experiment_tracking import sha256
from src.j2_bc_expert import PilotEnv
from src.j2_checkpoint import model_contract, read_checkpoint, save_checkpoint
from src.j2_first_legal import LegalReplay
from src.j2_sac_stages import actor_digest, frozen_audit, initialize_actor


FORMAT = "j2_c5cc6f_critic_replay_v1"
CHECKPOINT_KIND = "j2_c5cc6f_critic_pretrain_v1"
ACTOR_SHA256 = "ab518a0b17034cdc3031cbb20a66fdb5ea7c26e56fc59fe71252ef3cb1654b2a"
CONFIG = J2SACConfig(gamma=.999, learning_starts=5000)
EXECUTION = {"sumo": VERSION, "dt": .1, "speed_mode": 32, "lane_change_mode": 0,
             "lateral_period_steps": 5, "request_duration_s": 4.}
CATEGORIES = ("collision_terminal", "arrival_terminal", "danger_follow", "merge_wait",
              "low_speed", "precollision", "merge_opportunity")
DEFAULT_QUOTAS = dict(collision_terminal=.01, arrival_terminal=.01, danger_follow=.08,
                      merge_wait=.05, low_speed=.05, precollision=.08, merge_opportunity=.04)
NODES = (2000, 5000, 10000)


def data_contract():
    return {**model_contract("A", legal=True, critic_mode="live"), "execution": EXECUTION,
            "reward_version": PilotEnv.reward_version, "gamma": CONFIG.gamma, "capacity": CONFIG.replay_capacity}


def _validate_metadata(state, n):
    episodes = state["episode_id"]
    flags = state["categories"]
    if episodes.shape != (n,) or episodes.dtype != torch.int64 or (episodes < 0).any():
        raise ValueError("Replay episode identifiers are invalid")
    if set(flags) != set(CATEGORIES) or any(v.shape != (n,) or v.dtype != torch.bool for v in flags.values()):
        raise ValueError("Replay category masks are invalid")
    if (flags["collision_terminal"] & flags["arrival_terminal"]).any():
        raise ValueError("Terminal categories overlap")
    terminal = state["data"]["terminated"]
    if ((flags["collision_terminal"] | flags["arrival_terminal"]) & ~terminal).any():
        raise ValueError("Terminal category requires an actual terminal transition")
    if not state.get("provenance"):
        raise ValueError("Replay provenance is required")


def validate_dataset(state):
    if state.get("format") != FORMAT or state.get("contract") != data_contract():
        raise ValueError("Incompatible fixed J2 Critic Replay contract")
    data = state["data"]
    if set(data) != set(LegalReplay.SHAPES):
        raise ValueError("Invalid First-Legal Replay fields")
    n = len(data["reward"])
    if not 0 < n <= CONFIG.replay_capacity:
        raise ValueError("Invalid fixed Replay size")
    for key, shape in LegalReplay.SHAPES.items():
        value = data[key]
        expected_dtype = torch.bool if key in LegalReplay.FLAGS else torch.float32
        if value.shape != (n, *shape) or value.dtype != expected_dtype or not value.isfinite().all():
            raise ValueError(f"Invalid Replay field: {key}")
    if (data["terminated"] & data["truncated"]).any():
        raise ValueError("Replay terminal and cutoff flags overlap")
    current_due = data["lateral_mask"]
    successor_due = data["next_lateral_mask"]
    terminal = data["terminated"]
    nonterminal = ~terminal
    if not torch.equal(current_due, data["actor_obs"][:, -1] == 0) or not torch.equal(
            current_due, data["critic_obs"][:, -1] == 0):
        raise ValueError("Current Replay lateral clock mismatch")
    if not torch.equal(successor_due[nonterminal], data["next_actor_obs"][nonterminal, -1] == 0) or not torch.equal(
            successor_due[nonterminal], data["next_critic_obs"][nonterminal, -1] == 0):
        raise ValueError("Successor Replay lateral clock mismatch")
    if any(data[k][terminal].any() for k in ("next_actor_obs", "next_critic_obs", "next_bounds", "next_lateral_mask")):
        raise ValueError("True terminal transition has a Replay successor")
    for key in ("bounds", "next_bounds"):
        lo, hi = data[key].unbind(1)
        if ((lo < -5) | (lo > 0) | (hi < 0) | (hi > 5)).any():
            raise ValueError("Invalid First-Legal bounds")
    lon, lat = data["action"].unbind(1)
    lo, hi = data["bounds"].unbind(1)
    if ((lon.abs() > 5) | (lat < lo) | (lat > hi) | (~current_due & (lat != 0))).any():
        raise ValueError("Replay action violates First-Legal or asynchronous masking")
    _validate_metadata(state, n)
    return n


class Sampler:
    """Uniform draws plus optional capped, disjoint forced strata."""

    def __init__(self, state, seed, quotas=None, per_episode=4):
        self.rng = np.random.default_rng(seed)
        self.episodes = state["episode_id"].numpy()
        self.masks = {name: state["categories"][name].numpy() for name in CATEGORIES}
        self.quotas = quotas
        self.per_episode = per_episode
        self.pools = {}
        self.last_forced = np.empty(0,dtype=np.int64)
        if quotas is not None and (set(quotas) - set(CATEGORIES) or per_episode < 1 or
                                   any(not isfinite(v) or v < 0 for v in quotas.values()) or sum(quotas.values()) > .5):
            raise ValueError("Keys must be documented strata; total forced fraction must be at most 0.5")
        assigned = np.zeros(len(self.episodes), dtype=np.bool_)
        for name in CATEGORIES:
            eligible = np.flatnonzero(self.masks[name] & ~assigned)
            if quotas and quotas.get(name, 0):
                self.pools[name] = eligible
                assigned[eligible] = True

    def draw(self, size):
        n = len(self.episodes)
        if not self.quotas:
            return self.rng.integers(n, size=size), {}
        forced = []
        allocations = {}
        episode_counts = Counter()
        for name, pool in self.pools.items():
            requested = round(size * self.quotas[name])
            # At most 25% of an eligible pool per batch, with a one-slot floor.
            limit = min(requested, max(1, len(pool) // 4))
            chosen = 0
            if limit and len(pool):
                for slot in self.rng.permutation(pool):
                    episode = int(self.episodes[slot])
                    if episode_counts[episode] >= self.per_episode:
                        continue
                    forced.append(slot)
                    episode_counts[episode] += 1
                    chosen += 1
                    if chosen == limit:
                        break
            allocations[name] = chosen
        uniform = self.rng.integers(n, size=size-len(forced))
        self.last_forced = np.asarray(forced,dtype=np.int64)
        return self.rng.permutation(np.concatenate((self.last_forced, uniform))), allocations


def make_trainer(path, device, seed):
    torch.manual_seed(seed)
    if sha256(path) != ACTOR_SHA256:
        raise ValueError("Expected the pinned 65ef0e DAgger-4 Actor")
    trainer = J2SAC("A", CONFIG, device, critic_mode="live")
    initialization = initialize_actor(trainer, path, read_checkpoint(path), device)
    trainer.actor.eval().requires_grad_(False)
    trainer.log_alpha.requires_grad_(False)
    return trainer, initialization


@torch.no_grad()
def collision_probe(trainer, data, flags, device):
    mask = flags["collision_terminal"]
    n = int(mask.sum())
    if not n:
        return {"n": 0}
    q1, q2 = trainer.critic(data["critic_obs"][mask].to(device), data["action"][mask].to(device),
                            data["actor_obs"][mask].to(device))
    target = data["reward"][mask].to(device)
    return {"n": n, "target_mean": float(target.mean()), "q1_mean": float(q1.mean()), "q2_mean": float(q2.mean()),
            "min_q_abs_td": float((torch.minimum(q1, q2)-target).abs().mean()),
            "mean_abs_head_gap": float((q1-q2).abs().mean())}


def run(args):
    torch.set_num_threads(args.torch_threads)
    state = read_checkpoint(args.dataset)
    n = validate_dataset(state)
    quotas = (json.loads(args.quotas.read_text()) if args.quotas else DEFAULT_QUOTAS) if args.stratified else None
    sampler = Sampler(state, args.seed, quotas, args.per_episode)
    trainer, initialization = make_trainer(args.actor, args.device, args.seed)
    audit = frozen_audit(trainer)
    args.output.mkdir(parents=True, exist_ok=False)
    dataset_hash = sha256(args.dataset)
    curves = args.output / "metrics.jsonl"
    data = state["data"]
    slot_draws = np.zeros(n,dtype=np.int64)
    slot_forced = np.zeros(n,dtype=np.int64)
    nodes = sorted({0, args.updates, *(x for x in NODES if x <= args.updates)})
    with curves.open("x", buffering=1) as log:
        def publish(node):
            current = frozen_audit(trainer)
            if current != audit or any(p.grad is not None for p in trainer.actor.parameters()):
                raise RuntimeError("Actor, Actor optimizer or alpha changed in Critic pretraining")
            checkpoint = dict(kind=CHECKPOINT_KIND, contract=data_contract(), dataset_sha256=dataset_hash, rows=n,
                              progress={"critic_updates": node}, initialization=initialization, action_seed=args.seed,
                              sac=vars(CONFIG), actor=trainer.actor.state_dict(),
                              critic=trainer.critic.state_dict(), target_critic=trainer.target_critic.state_dict(),
                              critic_optimizer=trainer.critic_optimizer.state_dict(),
                              actor_optimizer=trainer.actor_optimizer.state_dict(),
                              alpha_optimizer=trainer.alpha_optimizer.state_dict(),
                              log_alpha=trainer.log_alpha.detach(), frozen_audit=current,
                              sampler_rng=sampler.rng.bit_generator.state, quotas=quotas)
            path = args.output / f"update-{node}.pt"
            save_checkpoint(path, checkpoint)
            log.write(json.dumps(dict(event="checkpoint", update=node, path=str(path), sha256=sha256(path),
                                      frozen=current, collision_train_probe=collision_probe(
                                          trainer, data, state["categories"], args.device)))+"\n")
        publish(0)
        for update in range(1, args.updates+1):
            ids, forced = sampler.draw(CONFIG.batch_size)
            np.add.at(slot_draws,ids,1)
            np.add.at(slot_forced,sampler.last_forced,1)
            batch = {k: v[ids].to(args.device) for k, v in data.items()}
            metrics = trainer.update_critic(batch)
            log.write(json.dumps(dict(event="update", update=update, alpha=float(trainer.log_alpha.detach().exp()),
                                      category_draws={name: int(v[ids].sum()) for name, v in sampler.masks.items()},
                                      forced_draws=forced, unique_slots=int(len(np.unique(ids))), **metrics),
                                 allow_nan=False)+"\n")
            if update in nodes:
                publish(update)
    with (args.output / "replay-draw-counts.npz").open("xb") as stream:
        np.savez_compressed(stream, draws=slot_draws, forced=slot_forced)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "actor", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--torch-threads", type=int, default=1)
    parser.add_argument("--updates", type=int, default=10000)
    parser.add_argument("--stratified", action="store_true")
    parser.add_argument("--quotas", type=Path)
    parser.add_argument("--per-episode", type=int, default=4)
    args = parser.parse_args()
    if args.updates < 1 or args.torch_threads < 1 or (args.quotas and not args.stratified):
        parser.error("Require positive updates/threads and --stratified for custom quotas")
    run(args)


if __name__ == "__main__":
    main()
