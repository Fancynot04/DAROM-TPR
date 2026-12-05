"""Single-Ego J2 policy variants and their shared joint Twin-Q."""

from dataclasses import dataclass
from math import log

import torch
from torch import nn
from torch.nn import functional as F

from src.agents.j2_darom_encoder import J2AsyncDAROMEncoder
from src.envs.j2_observation import (
    ACTOR_DIM, CONTROL_DIM, CONTROL_START, CRITIC_DIM, LEGACY_LAYOUT, native_layout,
)


ACTION_SCALE = 5.0
CRITIC_STATE_DIMS = {"live": CRITIC_DIM, "actor_only": ACTOR_DIM, "live_actor": CRITIC_DIM + CONTROL_START - 3}
HYBRID_VARIANT = "C-Hybrid"
NATIVE_HYBRID_VARIANT = "C-Hybrid-Native"
HYBRID_VARIANTS = (HYBRID_VARIANT, NATIVE_HYBRID_VARIANT)
HYBRID_ACTION_VERSION = "j2_categorical_legal_v1"
# Category indices are ordered left, keep, right. Commands use executor coordinates.
LATERAL_LABELS = ("left", "keep", "right")
LATERAL_ACTIONS = (ACTION_SCALE, 0., -ACTION_SCALE)
CONDITIONAL_VARIANTS = ("C-context", "C-full", *HYBRID_VARIANTS)
CONDITION_DIM = ACTOR_DIM - CONTROL_START + 2
POLICY_WIDTHS = {"A": 256, "B": 160, **dict.fromkeys(CONDITIONAL_VARIANTS, 160)}


def variant_layout(variant):
    return native_layout() if variant == NATIVE_HYBRID_VARIANT else LEGACY_LAYOUT


def map_lateral(proposal, log_prob, active, bounds):
    scale = torch.where(proposal >= 0, bounds[:, 1], -bounds[:, 0]) / ACTION_SCALE
    mapped = torch.where(active, proposal * scale, 0.)
    correction = torch.where(active, scale, 1.).log()
    return mapped, torch.where(active, log_prob - correction, 0.)


def lateral_condition(observation, active, mapped, variant):
    current = mapped / ACTION_SCALE if variant in ("C-full", *HYBRID_VARIANTS) else torch.zeros_like(mapped)
    return torch.cat((observation[:, -CONTROL_DIM:].detach(), active[:, None],
                      torch.where(active, current, 0.)[:, None]), dim=1)


def effective_action(action, lateral_mask):
    lateral = torch.where(lateral_mask, action[:, 1], 0.0)
    return torch.stack((action[:, 0], lateral), dim=-1)


@dataclass(frozen=True)
class PolicySample:
    raw_action: torch.Tensor
    action: torch.Tensor
    log_prob_by_dim: torch.Tensor
    lateral_probabilities: torch.Tensor | None = None

    @property
    def log_prob(self):
        return self.log_prob_by_dim.sum(dim=-1)


class GaussianHead(nn.Module):
    def __init__(self, width, dimensions):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(256, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU())
        self.mean = nn.Linear(width, dimensions)
        self.log_std = nn.Linear(width, dimensions)

    def forward(self, features, deterministic):
        hidden = self.mlp(features)
        distribution = torch.distributions.Normal(self.mean(hidden), self.log_std(hidden).clamp(-20.0, 2.0).exp())
        latent = distribution.loc if deterministic else distribution.rsample()
        # Density in the normalized tanh coordinates, before multiplying actions by 5.
        log_jacobian = 2 * (log(2) - latent - F.softplus(-2 * latent))
        return ACTION_SCALE * latent.tanh(), distribution.log_prob(latent) - log_jacobian

    def output_grad_norm(self, dimension):
        terms = [p.grad[dimension].square().sum() for layer in (self.mean, self.log_std)
                 for p in layer.parameters() if p.grad is not None]
        return float(torch.stack(terms).sum().sqrt()) if terms else 0.0


def categorical_mask(due, bounds):
    return torch.stack((due & (bounds[:, 1] == ACTION_SCALE), torch.ones_like(due),
                        due & (bounds[:, 0] == -ACTION_SCALE)), dim=1)


class CategoricalHead(nn.Module):
    def __init__(self, mlp, width):
        super().__init__()
        self.mlp = mlp
        self.logits = nn.Linear(width, len(LATERAL_LABELS))

    def forward(self, features):
        return self.logits(self.mlp(features))


@dataclass(frozen=True)
class HybridBranches:
    rows: torch.Tensor
    categories: torch.Tensor
    active: torch.Tensor
    legal_count: torch.Tensor
    action: torch.Tensor
    lon_log_prob: torch.Tensor
    lat_log_prob: torch.Tensor

    @property
    def probability(self):
        return self.lat_log_prob.exp()

    def per_state_sum(self, values):
        by_direction = values.new_zeros((len(self.active), len(LATERAL_LABELS)))
        return by_direction.index_put((self.rows, self.categories), values).sum(dim=1)


class J2Actor(nn.Module):
    def __init__(self, variant):
        super().__init__()
        if variant not in POLICY_WIDTHS:
            raise ValueError(f"Unknown J2 actor variant: {variant}")
        self.variant = variant
        self.encoder = J2AsyncDAROMEncoder(variant_layout(variant))
        width = POLICY_WIDTHS[variant]
        if variant == "A":
            self.shared = GaussianHead(width, 2)
        else:
            self.longitudinal = GaussianHead(width, 1)
            self.lateral = GaussianHead(width, 1)

        if variant in CONDITIONAL_VARIANTS:
            # Preserve the B weights and the RNG state used to initialize the Twin-Q.
            first = self.longitudinal.mlp[0]
            with torch.random.fork_rng(devices=[]), torch.no_grad():
                wider = nn.Linear(first.in_features + CONDITION_DIM, width)
                wider.weight[:, :first.in_features].copy_(first.weight)
                wider.weight[:, first.in_features:].zero_()
                wider.bias.copy_(first.bias)
            self.longitudinal.mlp[0] = wider
        if variant in HYBRID_VARIANTS:
            # Match C-full's initial encoder, longitudinal head and subsequent Twin-Q RNG.
            with torch.random.fork_rng(devices=[]):
                self.lateral = CategoricalHead(self.lateral.mlp, width)

    def _hybrid_policy(self, observation, due, bounds):
        legal = categorical_mask(due, bounds)
        count = legal.sum(dim=1)
        active = count > 1
        features = self.encoder(observation)
        rows = active.nonzero(as_tuple=True)[0]
        logp = features.new_zeros(legal.shape)
        if rows.numel():
            logits = self.lateral(features[rows]).masked_fill(~legal[rows], -torch.inf)
            logp = logp.index_copy(0, rows, logits.log_softmax(dim=1))
        return features, legal, count, active, logp.masked_fill(~legal, -torch.inf)

    def _hybrid_longitudinal(self, obs, features, active, categories, deterministic):
        mapped = features.new_tensor(LATERAL_ACTIONS)[categories]
        condition = lateral_condition(obs, active, mapped, self.variant)
        lon, logp = self.longitudinal(torch.cat((features, condition), dim=1), deterministic)
        return torch.stack((lon[:, 0], mapped), dim=1), logp[:, 0]

    def hybrid_branches(self, observation, due, bounds):
        features, legal, count, active, logp = self._hybrid_policy(observation, due, bounds)
        rows, categories = legal.nonzero(as_tuple=True)
        action, lon_logp = self._hybrid_longitudinal(observation[rows], features[rows], active[rows],
                                                    categories, False)
        return HybridBranches(rows, categories, active, count, action, lon_logp, logp[rows, categories])

    def _hybrid_sample(self, observation, due, bounds, deterministic, forced_mapped):
        features, legal, _, active, logp = self._hybrid_policy(observation, due, bounds)
        categories = torch.ones_like(active, dtype=torch.long)
        if forced_mapped is not None:
            matches = forced_mapped[:, None] == features.new_tensor(LATERAL_ACTIONS)
            if not deterministic or not (matches & legal).any(dim=1).all():
                raise ValueError("Invalid fixed categorical lateral intervention")
            categories = matches.long().argmax(dim=1)
        else:
            rows = active.nonzero(as_tuple=True)[0]
            if rows.numel():
                if deterministic:
                    best = logp[rows].argmax(dim=1)
                    best = torch.where(logp[rows, 1] == logp[rows, best], 1, best)
                else:
                    best = torch.distributions.Categorical(logits=logp[rows]).sample()
                categories[rows] = best
        action, lon_logp = self._hybrid_longitudinal(observation, features, active, categories, deterministic)
        if forced_mapped is not None:
            return action
        lat_logp = logp.gather(1, categories[:, None])[:, 0]
        return PolicySample(action, action, torch.stack((lon_logp, lat_logp), dim=1), logp.exp())

    def conditional_sample(self, observation, due, bounds, *, deterministic=False, forced_mapped=None):
        if self.variant in HYBRID_VARIANTS:
            return self._hybrid_sample(observation, due, bounds, deterministic, forced_mapped)
        active = due & (bounds[:, 1] > bounds[:, 0])
        features = self.encoder(observation)
        indices = active.nonzero(as_tuple=True)[0]
        proposal = features.new_zeros(len(features))
        lat_logp = torch.zeros_like(proposal)
        if forced_mapped is None:
            if indices.numel():
                values, density = self.lateral(features.index_select(0, indices), deterministic)
                proposal = proposal.index_copy(0, indices, values[:, 0])
                lat_logp = lat_logp.index_copy(0, indices, density[:, 0])
            mapped, lat_logp = map_lateral(proposal, lat_logp, active, bounds)
        else:
            if not deterministic or ((forced_mapped < bounds[:, 0]) | (forced_mapped > bounds[:, 1])
                                     | (~active & (forced_mapped != 0))).any():
                raise ValueError("Invalid fixed lateral intervention")
            mapped = forced_mapped
        condition = lateral_condition(observation, active, mapped, self.variant)
        lon, lon_logp = self.longitudinal(torch.cat((features, condition), dim=1), deterministic)
        action = torch.stack((lon[:, 0], mapped), dim=1)
        if forced_mapped is not None:
            return action
        raw = torch.stack((lon[:, 0], proposal), dim=1)
        return PolicySample(raw, action, torch.stack((lon_logp[:, 0], lat_logp), dim=1))

    def forward(self, observation, lateral_mask, *, deterministic=False, bounds=None):
        if observation.ndim != 2 or lateral_mask.shape != observation.shape[:1] or lateral_mask.dtype != torch.bool:
            raise ValueError("J2 Actor expects batched observations and a boolean lateral mask per sample")
        if self.variant in CONDITIONAL_VARIANTS:
            if bounds is None:
                raise ValueError("Conditional policy requires First-Legal bounds")
            return self.conditional_sample(observation, lateral_mask, bounds, deterministic=deterministic)
        features = self.encoder(observation)
        if self.variant == "A":
            raw, log_prob = self.shared(features, deterministic)
            return PolicySample(raw, effective_action(raw, lateral_mask), effective_action(log_prob, lateral_mask))

        lon_action, lon_log_prob = self.longitudinal(features, deterministic)
        indices = lateral_mask.nonzero(as_tuple=True)[0]
        lat_action = torch.zeros_like(lon_action)
        lat_log_prob = torch.zeros_like(lon_log_prob)
        if indices.numel():
            action, log_prob = self.lateral(features.index_select(0, indices), deterministic)
            lat_action = lat_action.index_copy(0, indices, action)
            lat_log_prob = lat_log_prob.index_copy(0, indices, log_prob)
        actions = torch.cat((lon_action, lat_action), dim=-1)
        return PolicySample(actions, actions, torch.cat((lon_log_prob, lat_log_prob), dim=-1))

    def output_grad_norms(self):
        if self.variant == "A":
            return self.shared.output_grad_norm(0), self.shared.output_grad_norm(1)
        if self.variant in HYBRID_VARIANTS:
            gradients = [p.grad.square().sum() for p in self.lateral.logits.parameters() if p.grad is not None]
            lateral = float(torch.stack(gradients).sum().sqrt()) if gradients else 0.
            return self.longitudinal.output_grad_norm(0), lateral
        return self.longitudinal.output_grad_norm(0), self.lateral.output_grad_norm(0)

    def parameter_counts(self):
        heads = (self.shared,) if self.variant == "A" else (self.longitudinal, self.lateral)
        gaussian = heads[:1] if self.variant in HYBRID_VARIANTS else heads
        return {
            "encoder": sum(p.numel() for p in self.encoder.parameters()),
            "policy_mlp": sum(p.numel() for head in heads for p in head.mlp.parameters()),
            "gaussian_outputs": sum(p.numel() for head in gaussian for layer in (head.mean, head.log_std)
                                    for p in layer.parameters()),
            **({"categorical_outputs": sum(p.numel() for p in self.lateral.logits.parameters())}
               if self.variant in HYBRID_VARIANTS else {}),
            "actor_total": sum(p.numel() for p in self.parameters()),
        }


class J2TwinQ(nn.Module):
    def __init__(self, mode="live", layout=LEGACY_LAYOUT):
        super().__init__()
        if mode not in CRITIC_STATE_DIMS or (layout.native and mode != "live"):
            raise ValueError(f"Unknown J2 critic mode: {mode}")
        self.mode = mode
        self.layout = layout
        self.register_buffer("traffic_scale", torch.tensor(layout.scale, dtype=torch.float32))
        width = (layout.critic_dim if mode == "live" else CRITIC_STATE_DIMS[mode]) + 2
        self.q1 = self._network(width)
        self.q2 = self._network(width)

    @staticmethod
    def _network(width):
        return nn.Sequential(nn.Linear(width, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 1))

    def forward(self, state, action, actor_obs=None):
        parts = []
        layout = self.layout
        if self.mode != "actor_only":
            if state.shape != (len(action), layout.critic_dim):
                raise ValueError("Expected a batch of live J2 observations")
            parts.extend((state[:, :layout.traffic] / self.traffic_scale, state[:, layout.traffic:]))
        if self.mode != "live":
            if actor_obs is None or actor_obs.shape != (len(action), layout.actor_dim):
                raise ValueError("Expected a matching batch of J2 Actor observations")
            start = 0 if self.mode == "actor_only" else 3
            parts.extend((actor_obs[:, start:layout.traffic] / self.traffic_scale[start:],
                          actor_obs[:, layout.traffic:layout.history_end] / ACTION_SCALE,
                          actor_obs[:, layout.history_end:layout.control_start] / 20.0))
            if self.mode == "actor_only":
                parts.append(actor_obs[:, layout.control_start:])
        if action.ndim != 2 or action.shape[1] != 2:
            raise ValueError("Expected joint 2-dimensional J2 actions")
        inputs = torch.cat((*parts, action / ACTION_SCALE), dim=-1)
        return self.q1(inputs).squeeze(-1), self.q2(inputs).squeeze(-1)
