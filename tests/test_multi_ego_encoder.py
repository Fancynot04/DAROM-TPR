"""Check the legacy encoder against a single J2 policy observation."""
import numpy as np
import torch
from gymnasium import spaces
from src.delay_encoder import DelayAwareGRUEncoder


def test_single_ego_encoder_shape():
    space = spaces.Box(-5000., 5000., shape=(134,), dtype=np.float32)
    encoder = DelayAwareGRUEncoder(observation_space=space, act_dim=2, hist_len=20,
                                   delay_dim=1, features_dim=256, gru_hidden=64,
                                   input_mode="antwerp_scaled_reversed", nav_dim=0)
    with torch.inference_mode():
        features = encoder.eval()(torch.zeros((1, 134)))
    assert features.shape == (1, 256)
    assert torch.isfinite(features).all()
