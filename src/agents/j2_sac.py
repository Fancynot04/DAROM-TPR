"""Continuous and hybrid SAC updates for J2."""

from copy import deepcopy
from dataclasses import dataclass
from math import isfinite, log

import torch
from torch import nn

from src.agents.j2_policy import (
    CONDITIONAL_VARIANTS, HYBRID_VARIANTS, LATERAL_LABELS, J2Actor, J2TwinQ, categorical_mask, effective_action, variant_layout,
)


LON_TARGET_ENTROPY = -1.0
LAT_TARGET_FRACTION = .7


@dataclass(frozen=True)
class J2SACConfig:
    gamma: float = .99
    tau: float = .005
    learning_rate: float = 3e-5
    initial_alpha: float = .01
    batch_size: int = 512
    replay_capacity: int = 1_000_000
    learning_starts: int = 100
    train_every: int = 1

    def __post_init__(self):
        if not 0 <= self.gamma <= 1 or not 0 < self.tau <= 1:
            raise ValueError("Invalid SAC discount or Polyak coefficient")
        if any(not isfinite(x) or x <= 0 for x in (self.learning_rate, self.initial_alpha)):
            raise ValueError("Invalid SAC learning rate or initial alpha")
        if not 0 < self.batch_size <= self.replay_capacity or self.learning_starts < 0 or self.train_every < 1:
            raise ValueError("Invalid SAC replay or update schedule")


def temperature_loss(log_alpha, log_prob, lateral_mask):
    target_entropy = -1.0 - lateral_mask.to(dtype=log_prob.dtype)
    return -(log_alpha * (log_prob.detach() + target_entropy)).mean()


def hybrid_actor_losses(branches, q, lon_alpha, lat_alpha):
    conditional_cost = lon_alpha * branches.lon_log_prob - q
    p = branches.probability
    lon_loss = branches.per_state_sum(p.detach() * conditional_cost).mean()
    lat_cost = branches.per_state_sum(p * (conditional_cost.detach() + lat_alpha * branches.lat_log_prob))
    lat_loss = lat_cost[branches.active].mean() if branches.active.any() else None
    return lon_loss, lat_loss


def _backward(loss, optimizer, parameters, max_norm):
    if not torch.isfinite(loss):
        raise RuntimeError("Non-finite J2 SAC loss")
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    return nn.utils.clip_grad_norm_(parameters, max_norm, error_if_nonfinite=True)


class J2SAC:
    def __init__(self, variant, config=J2SACConfig(), device="cpu", *, critic_mode="live"):
        if variant in HYBRID_VARIANTS and critic_mode != "live":
            raise ValueError("C-Hybrid requires a live Critic")
        self.config = config
        self.variant = variant
        self.actor = J2Actor(variant).to(device)
        self.critic = J2TwinQ(critic_mode, variant_layout(variant)).to(device)
        self.target_critic = deepcopy(self.critic).eval().requires_grad_(False)
        self.log_alpha = nn.Parameter(torch.tensor(log(config.initial_alpha), dtype=torch.float32, device=device))
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=config.learning_rate)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=config.learning_rate)
        self.alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=config.learning_rate)
        if variant in HYBRID_VARIANTS:
            self.log_lat_alpha = nn.Parameter(self.log_alpha.detach().clone())
            self.lat_alpha_optimizer = torch.optim.Adam([self.log_lat_alpha], lr=config.learning_rate)

    def _policy_sample(self, obs, mask, bounds):
        if self.variant in CONDITIONAL_VARIANTS:
            sample = self.actor(obs, mask, bounds=bounds)
            return sample, mask & (bounds[:, 1] > bounds[:, 0])
        if bounds is None:
            return self.actor(obs, mask), mask
        from src.j2_first_legal import map_sample
        active = mask & (bounds[:, 1] > bounds[:, 0])
        return map_sample(self.actor(obs, active), active, bounds), active

    @torch.no_grad()
    def td_target(self, batch):
        target = batch["reward"].clone()
        bootstrap = ~batch["terminated"]
        if bootstrap.any():
            bounds = batch.get("next_bounds")
            next_actor_obs = batch["next_actor_obs"][bootstrap]
            if self.variant in HYBRID_VARIANTS:
                branches = self.actor.hybrid_branches(next_actor_obs, batch["next_lateral_mask"][bootstrap],
                                                      bounds[bootstrap])
                q1, q2 = self.target_critic(batch["next_critic_obs"][bootstrap][branches.rows], branches.action)
                soft_value = (torch.minimum(q1, q2) - self.log_alpha.exp() * branches.lon_log_prob
                              - self.log_lat_alpha.exp() * branches.lat_log_prob)
                target[bootstrap] += self.config.gamma * branches.per_state_sum(branches.probability * soft_value)
                return target
            sample, _ = self._policy_sample(next_actor_obs, batch["next_lateral_mask"][bootstrap],
                                            bounds[bootstrap] if bounds is not None else None)
            q1, q2 = self.target_critic(batch["next_critic_obs"][bootstrap], sample.action, next_actor_obs)
            target[bootstrap] += self.config.gamma * (torch.minimum(q1, q2) - self.log_alpha.exp() * sample.log_prob)
        return target

    @torch.no_grad()
    def soft_update_target(self):
        for target, online in zip(self.target_critic.parameters(), self.critic.parameters()):
            target.lerp_(online, self.config.tau)

    def update(self, batch):
        mask = batch["lateral_mask"]
        current_action = effective_action(batch["action"], mask)
        target = self.td_target(batch)
        q1, q2 = self.critic(batch["critic_obs"], current_action, batch["actor_obs"])
        q1_loss, q2_loss = ((q1 - target).square().mean(), (q2 - target).square().mean())
        critic_grad = _backward(q1_loss + q2_loss, self.critic_optimizer, self.critic.parameters(), 10.0)
        self.critic_optimizer.step()
        self.soft_update_target()

        metrics = {
            "q1_loss": float(q1_loss.detach()), "q2_loss": float(q2_loss.detach()),
            "q1_mean": float(q1.detach().mean()), "q2_mean": float(q2.detach().mean()), "target_mean": float(target.mean()),
            "critic_grad_norm": float(critic_grad),
        }
        if self.variant in HYBRID_VARIANTS:
            return {**metrics, **self._update_hybrid_policy(batch)}

        self.critic.requires_grad_(False)
        try:
            sample, active = self._policy_sample(batch["actor_obs"], mask, batch.get("bounds"))
            policy_q1, policy_q2 = self.critic(batch["critic_obs"], sample.action, batch["actor_obs"])
            actor_loss = (self.log_alpha.detach().exp() * sample.log_prob - torch.minimum(policy_q1, policy_q2)).mean()
            actor_grad = _backward(actor_loss, self.actor_optimizer, self.actor.parameters(), 10.0)
            lon_grad, lat_grad = self.actor.output_grad_norms()
            encoder_grad = torch.stack([p.grad.square().sum() for p in self.actor.encoder.parameters()]).sum().sqrt()
            self.actor_optimizer.step()
        finally:
            self.critic.requires_grad_(True)

        with torch.no_grad():
            entropy_sample, active = self._policy_sample(batch["actor_obs"], mask, batch.get("bounds"))
        alpha_loss = temperature_loss(self.log_alpha, entropy_sample.log_prob, active)
        alpha_grad = _backward(alpha_loss, self.alpha_optimizer, [self.log_alpha], float("inf"))
        self.alpha_optimizer.step()
        lat_count = int(active.sum())
        lon_log_prob = float(entropy_sample.log_prob_by_dim[:, 0].mean())
        lat_log_prob = float(entropy_sample.log_prob_by_dim[:, 1].sum()) / lat_count if lat_count else None
        alpha = float(self.log_alpha.detach().exp())
        if not isfinite(alpha) or alpha <= 0:
            raise RuntimeError("Non-finite or zero J2 SAC alpha")
        return {
            **metrics,
            "actor_loss": float(actor_loss.detach()), "alpha_loss": float(alpha_loss.detach()), "alpha": alpha,
            "lon_log_prob": lon_log_prob, "lat_log_prob": lat_log_prob,
            "lon_entropy": -lon_log_prob, "lat_entropy": -lat_log_prob if lat_log_prob is not None else None,
            "lon_output_grad_norm": lon_grad, "lat_output_grad_norm": lat_grad, "encoder_grad_norm": float(encoder_grad),
            "actor_grad_norm": float(actor_grad), "alpha_grad_norm": float(alpha_grad),
            "lateral_batch_count": lat_count,
        }

    def _update_hybrid_policy(self, batch):
        obs, due, bounds = batch["actor_obs"], batch["lateral_mask"], batch["bounds"]
        self.critic.requires_grad_(False)
        try:
            branches = self.actor.hybrid_branches(obs, due, bounds)
            q1, q2 = self.critic(batch["critic_obs"][branches.rows], branches.action)
            lon_loss, lat_loss = hybrid_actor_losses(
                branches, torch.minimum(q1, q2), self.log_alpha.detach().exp(), self.log_lat_alpha.detach().exp(),
            )
            loss = lon_loss if lat_loss is None else lon_loss + lat_loss
            grad = _backward(loss, self.actor_optimizer, self.actor.parameters(), 10.0)
            lon_grad, lat_grad = self.actor.output_grad_norms()
            encoder_grad = torch.stack([p.grad.square().sum() for p in self.actor.encoder.parameters()]).sum().sqrt()
            self.actor_optimizer.step()
        finally:
            self.critic.requires_grad_(True)

        with torch.no_grad():
            entropy = self.actor.hybrid_branches(obs, due, bounds)
            p = entropy.probability
            lon_logp = entropy.per_state_sum(p * entropy.lon_log_prob)
            lat_logp = entropy.per_state_sum(p * entropy.lat_log_prob)[entropy.active]
            lat_targets = LAT_TARGET_FRACTION * entropy.legal_count[entropy.active].to(obs.dtype).log()
        lon_alpha_loss = -(self.log_alpha * (lon_logp + LON_TARGET_ENTROPY)).mean()
        lon_alpha_grad = _backward(lon_alpha_loss, self.alpha_optimizer, [self.log_alpha], float("inf"))
        self.alpha_optimizer.step()
        lat_alpha_loss = lat_alpha_grad = None
        if lat_logp.numel():
            lat_alpha_loss = -(self.log_lat_alpha * (lat_logp + lat_targets)).mean()
            lat_alpha_grad = _backward(lat_alpha_loss, self.lat_alpha_optimizer, [self.log_lat_alpha], float("inf"))
            self.lat_alpha_optimizer.step()
        lon_alpha, lat_alpha = (float(parameter.detach().exp()) for parameter in (self.log_alpha, self.log_lat_alpha))
        if any(not isfinite(alpha) or alpha <= 0 for alpha in (lon_alpha, lat_alpha)):
            raise RuntimeError("Non-finite or zero J2 SAC alpha")

        result = dict(actor_loss=float(loss.detach()), lon_actor_loss=float(lon_loss.detach()),
                      lat_actor_loss=float(lat_loss.detach()) if lat_loss is not None else None,
                      lon_alpha=lon_alpha, lat_alpha=lat_alpha, lon_alpha_loss=float(lon_alpha_loss.detach()),
                      lat_alpha_loss=float(lat_alpha_loss.detach()) if lat_alpha_loss is not None else None,
                      lon_alpha_grad_norm=float(lon_alpha_grad),
                      lat_alpha_grad_norm=float(lat_alpha_grad) if lat_alpha_grad is not None else None,
                      lon_entropy=float(-lon_logp.mean()), lon_target_entropy=LON_TARGET_ENTROPY,
                      lat_entropy=float(-lat_logp.mean()) if lat_logp.numel() else None,
                      lat_target_entropy=float(lat_targets.mean()) if lat_targets.numel() else None,
                      lateral_batch_count=lat_logp.numel(), lateral_due_batch_count=int(due.sum()),
                      actor_grad_norm=float(grad), encoder_grad_norm=float(encoder_grad),
                      lon_output_grad_norm=lon_grad, lat_output_grad_norm=lat_grad)
        return {**result, **self._hybrid_diagnostics(branches, q1, q2, batch)}

    @staticmethod
    @torch.no_grad()
    def _hybrid_diagnostics(branches, q1, q2, batch):
        active_rows = branches.active.nonzero(as_tuple=True)[0]
        if not active_rows.numel():
            return dict(lateral_probability_mean=None, conditional_action_q=None, opportunity_action_q=None)
        probability = branches.probability
        by_direction = probability.new_zeros((len(branches.active), len(LATERAL_LABELS)))
        by_direction[branches.rows, branches.categories] = probability
        means = dict(zip(LATERAL_LABELS, by_direction[active_rows].mean(dim=0).tolist()))
        def example(row):
            take = branches.rows == row
            values = torch.stack((probability[take], branches.action[take, 0], q1[take], q2[take]), dim=1)
            directions = {LATERAL_LABELS[index]: dict(probability=p, acceleration_mps2=lon, q1=first, q2=second,
                                                       min_q=min(first, second))
                          for index, (p, lon, first, second) in zip(branches.categories[take].tolist(), values.tolist())}
            return dict(batch_row=int(row), directions=directions)

        opportunity = None
        if "candidate_left" in batch:
            legal = categorical_mask(batch["lateral_mask"], batch["bounds"])
            candidates = (batch["candidate_left"] & legal[:, 0]) | (batch["candidate_right"] & legal[:, 2])
            eligible = active_rows[candidates[active_rows]]
            if eligible.numel():
                opportunity = example(eligible[0])
                opportunity["candidate_directions"] = [name for name in ("left", "right")
                                                        if batch[f"candidate_{name}"][eligible[0]]
                                                        and name in opportunity["directions"]]
        return dict(lateral_probability_mean=means, conditional_action_q=example(active_rows[0]),
                    opportunity_action_q=opportunity)
