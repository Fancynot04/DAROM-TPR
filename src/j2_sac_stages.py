"""Actor-only transfer and the replay prefill / Critic warm-up audit."""

from hashlib import sha256
import json

import torch

from src.envs.j2_observation import ACTOR_DIM
from src.experiment_tracking import sha256 as file_sha256
from src.j2_bc import actor_from_state


def actor_digest(actor):
    digest = sha256()
    for name, value in sorted(actor.state_dict().items()):
        digest.update(name.encode() + b"\0")
        if isinstance(value, torch.Tensor):
            value = value.detach().cpu().contiguous()
            digest.update(str((value.dtype, tuple(value.shape))).encode() + b"\0")
            digest.update(value.numpy().tobytes())
        else:
            digest.update(json.dumps(value, sort_keys=True).encode())
    return digest.hexdigest()


def initialize_actor(trainer, path, state, device):
    allowed = {"format", "variant", "architecture", "contract", "actor", "fit_seeds",
               "fit_routes", "latent_log_std", "dagger"}
    if not isinstance(state, dict) or state.keys() - allowed or state.get("variant") != trainer.actor.variant:
        raise ValueError("Expected an Actor-only checkpoint for the requested J2 variant")
    tensors = trainer.actor.state_dict()
    weights = state["actor"]
    for name, tensor in tensors.items():
        if not isinstance(tensor, torch.Tensor):
            continue
        value = weights.get(name)
        if not isinstance(value, torch.Tensor) or value.dtype != tensor.dtype or not value.isfinite().all():
            raise ValueError(f"Invalid Actor tensor: {name}")
    if not torch.equal(weights["encoder.observation_scale"], tensors["encoder.observation_scale"].cpu()):
        raise ValueError("Incompatible Actor normalization buffer")

    device = torch.device(device)
    devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
    differences = {}
    with torch.random.fork_rng(devices=devices):
        reference = actor_from_state(state).to(device)
        trainer.actor.load_state_dict(weights, strict=True)
        if actor_digest(reference) != actor_digest(trainer.actor):
            raise RuntimeError("Actor initialization changed the exported state")
        training = trainer.actor.training
        trainer.actor.eval()
        try:
            differences = _compare_actions(reference, trainer.actor, device, devices)
        finally:
            trainer.actor.train(training)
    return {"path": str(path.resolve()), "sha256": file_sha256(path),
            "actor_state_sha256": actor_digest(trainer.actor), "action_probe_seed": 64721,
            "action_probe_max_abs_difference": differences,
            "export_latent_log_std": state.get("latent_log_std")}


@torch.inference_mode()
def _compare_actions(reference, loaded, device, devices):
    obs = torch.linspace(0, 1, 8 * ACTOR_DIM, device=device).reshape(8, ACTOR_DIM)
    mask = torch.arange(len(obs), device=device) % 2 == 0
    probe_seed = 64721
    differences = {}
    for deterministic in (True, False):
        samples = []
        for actor in (reference, loaded):
            rng = torch.Generator(device=device).manual_seed(probe_seed)
            if devices:
                torch.cuda.set_rng_state(rng.get_state(), device=devices[0])
            else:
                torch.random.set_rng_state(rng.get_state())
            samples.append(actor(obs, mask, deterministic=deterministic))
        mode = "deterministic" if deterministic else "sampled"
        differences[mode] = {}
        for field in ("raw_action", "action", "log_prob_by_dim"):
            x, y = (getattr(sample, field) for sample in samples)
            torch.testing.assert_close(x, y, atol=2e-6, rtol=2e-6)
            differences[mode][field] = float((x - y).abs().max())
    return differences


def frozen_audit(trainer):
    return {"actor_state_sha256": actor_digest(trainer.actor), "log_alpha": float(trainer.log_alpha.detach()),
            "actor_optimizer_slots": len(trainer.actor_optimizer.state),
            "alpha_optimizer_slots": len(trainer.alpha_optimizer.state)}
