import json
from types import SimpleNamespace

import pytest
import torch

from src.agents.j2_sac import J2SAC, J2SACConfig
from src.j2_r0 import R0Parameters
from src.experiment_tracking import sha256
from src.j2_training import _resolve_training, _training_source


def options(r0=None, gamma=None):
    args = {key: None for key in J2SACConfig.__dataclass_fields__}
    args.update(variant="A", steps=600, resume=None, additional_steps=None, checkpoint_every=None,
                seed=None, max_active_steps=None, device=None, pause_after_episode=None,
                r0_parameters=r0, gamma=gamma)
    return SimpleNamespace(**args)


def test_gamma_explicit_for_r0_and_legacy_defaults():
    assert _resolve_training(options(), None).gamma == .99
    assert _resolve_training(options(R0Parameters(.5)), None).gamma == .99
    assert _resolve_training(options(R0Parameters(.5), .995), None).gamma == .995
    with pytest.raises(ValueError, match="legacy requires"):
        _resolve_training(options(gamma=.995), None)


def test_gamma_reaches_td_target_and_terminal_stays_exact():
    trainer = J2SAC("A", J2SACConfig(gamma=.995))
    with torch.no_grad():
        for parameter in trainer.target_critic.parameters():
            parameter.zero_()
        trainer.target_critic.q1[-1].bias.fill_(4.)
        trainer.target_critic.q2[-1].bias.fill_(4.)
        trainer.log_alpha.fill_(-60.)
    batch = dict(reward=torch.tensor([-.05, -400.05]), terminated=torch.tensor([False, True]),
                 next_actor_obs=torch.zeros(2, 139), next_critic_obs=torch.zeros(2, 98),
                 next_lateral_mask=torch.tensor([False, True]))
    assert trainer.td_target(batch).tolist() == pytest.approx([-.05 + .995 * 4., -400.05])


def test_packaged_source_is_recorded_without_git(tmp_path):
    manifest = tmp_path / "source.json"
    manifest.write_text(json.dumps({"commit": "a" * 40, "dirty": True}))
    checksums = tmp_path / "snapshot.sha256"
    checksums.write_text("source hash manifest")
    assert _training_source(manifest) == dict(commit="a" * 40, dirty=True, manifest_sha256=sha256(manifest),
                                              source_checksums_sha256=sha256(checksums))
