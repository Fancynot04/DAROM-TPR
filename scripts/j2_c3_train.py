"""Train the three observation ablations from one C2-C batch and target-policy draw."""
import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from src.agents.j2_sac import J2SAC
from src.experiment_tracking import sha256
from src.j2_checkpoint import read_checkpoint, save_checkpoint
from src.j2_critic_pretrain import ACTOR_SHA256, CONFIG, DEFAULT_QUOTAS, NODES, Sampler, validate_dataset
from src.j2_sac_stages import frozen_audit, initialize_actor


MODES = ("live", "actor_only", "live_actor")
REPLAY_SHA = "7d5091e7d70771010daba9c96072cb52fc30154858b45b3ad587308d6b5670b4"


def train(dataset, actor, output, device):
    if sha256(dataset) != REPLAY_SHA or sha256(actor) != ACTOR_SHA256:
        raise ValueError("Expected the archived C2-C Replay and DAgger-4 Actor")
    state = read_checkpoint(dataset)
    if validate_dataset(state) != 199892:
        raise ValueError("Unexpected C2-C row count")
    sampler = Sampler(state, 42, DEFAULT_QUOTAS, 4)
    data = state["data"]
    trainers = {}
    audits = {}
    weights = read_checkpoint(actor)
    for mode in MODES:
        torch.manual_seed(42)
        trainer = J2SAC("A", CONFIG, device, critic_mode=mode)
        initialize_actor(trainer, actor, weights, device)
        trainer.actor.eval().requires_grad_(False)
        trainer.log_alpha.requires_grad_(False)
        trainers[mode] = trainer
        audits[mode] = frozen_audit(trainer)
    if any(audit != audits["live"] for audit in audits.values()):
        raise RuntimeError("Inconsistent frozen policy")
    output.mkdir(parents=True, exist_ok=False)
    digest = hashlib.sha256()
    with ExitStack() as stack:
        logs = {}
        for mode in MODES:
            (output / mode).mkdir()
            logs[mode] = stack.enter_context((output / mode / "metrics.jsonl").open("x", buffering=1))
        indices = np.lib.format.open_memmap(output / "indices.npy", mode="w+", dtype="<i4",
                                            shape=(10000, CONFIG.batch_size))
        for step in range(10001):
            if step:
                ids, _ = sampler.draw(CONFIG.batch_size)
                indices[step-1] = ids
                digest.update(indices[step-1].tobytes())
                batch = {k: v[ids].to(device) for k, v in data.items()}
            for mode, trainer in trainers.items():
                if step:
                    # The only stochastic operation in update_critic is the frozen successor Actor draw.
                    torch.manual_seed(42000000 + step)
                    metrics = trainer.update_critic(batch)
                    logs[mode].write(json.dumps(dict(step=step, **metrics), allow_nan=False) + "\n")
                if step in (0, *NODES):
                    audit = frozen_audit(trainer)
                    if audit != audits[mode] or any(p.grad is not None for p in trainer.actor.parameters()):
                        raise RuntimeError("Frozen Actor/temperature audit failed")
                    save_checkpoint(output / mode / f"update-{step}.pt", dict(
                        mode=mode, critic=trainer.critic.state_dict(), target_critic=trainer.target_critic.state_dict(),
                        critic_optimizer=trainer.critic_optimizer.state_dict(), step=step, actor_updates=0,
                        alpha_updates=0, sac=vars(CONFIG), frozen_audit=audit, actor_file_sha256=ACTOR_SHA256,
                        dataset_sha256=REPLAY_SHA, sampled_indices_sha256=digest.hexdigest()))
            if step in NODES:
                indices.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "actor", "output"):
        parser.add_argument("--"+name, required=True, type=Path)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    torch.set_num_threads(1)
    train(args.dataset, args.actor, args.output, args.device)
