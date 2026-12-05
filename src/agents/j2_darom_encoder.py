"""DAROM-GRU encoder for the versioned J2 single-Ego observation."""

import torch
from torch import nn

from src.envs.j2_observation import CONTROL_DIM, LEGACY_LAYOUT


class J2AsyncDAROMEncoder(nn.Module):
    features_dim = 256

    def __init__(self, layout=LEGACY_LAYOUT):
        super().__init__()
        self.layout = layout
        self.register_buffer("observation_scale", torch.tensor(layout.scale))
        self.obs_encoder = nn.Sequential(
            nn.Linear(layout.traffic, 64), nn.LayerNorm(64), nn.ReLU(),
            nn.Linear(64, 64), nn.LayerNorm(64), nn.ReLU(),
        )
        self.gru = nn.GRU(2, 64, batch_first=True)
        self.fusion = nn.Sequential(
            nn.Linear(64 + 64 + 1 + CONTROL_DIM, 128), nn.LayerNorm(128), nn.Tanh(),
            nn.Linear(128, self.features_dim), nn.LayerNorm(self.features_dim), nn.Tanh(),
        )

    def forward(self, obs):
        layout = self.layout
        if obs.ndim not in (1, 2) or obs.shape[-1] != layout.actor_dim:
            raise ValueError(f"Expected {layout.actor_dim} features in the J2 observation layout")
        if obs.ndim == 1:
            obs = obs.unsqueeze(0)
        traffic = self.obs_encoder(obs[:, :layout.traffic] / self.observation_scale)
        history = obs[:, layout.traffic:layout.history_end].reshape(obs.shape[0], 20, 2).flip(1) / 5.0
        _, last_hidden = self.gru(history)
        age = obs[:, layout.history_end:layout.control_start] / 20.0
        controls = obs[:, layout.control_start:]
        return self.fusion(torch.cat((traffic, last_hidden.squeeze(0), age, controls), dim=-1))

    def get_extra_state(self):
        return self.layout.schema()

    def set_extra_state(self, state):
        if state != self.layout.schema():
            raise ValueError("Incompatible J2 encoder observation version and layout")

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        # Enforce the layout for nested and non-strict loads as well.
        self.set_extra_state(state_dict.get(prefix + "_extra_state"))
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)
