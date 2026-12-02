from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
import torch

from scripts.j2_c2_replay import select_historical
from scripts.j2_c2_evaluate import _metrics, _paired_lower
from scripts.j2_c2_finetune import read_selected
from src.j2_critic_pretrain import CATEGORIES, CONFIG, FORMAT, Sampler, data_contract, make_trainer, validate_dataset
from src.j2_first_legal import LegalReplay
from src.j2_sac_stages import frozen_audit


def synthetic(size=64):
    fields = {k: torch.zeros((size, *shape), dtype=torch.bool if k in LegalReplay.FLAGS else torch.float32)
              for k, shape in LegalReplay.SHAPES.items()}
    fields["lateral_mask"].fill_(True)
    fields["next_lateral_mask"].fill_(True)
    fields["bounds"][:] = fields["next_bounds"][:] = torch.tensor([-5.,5.])
    masks = {k: torch.zeros(size, dtype=torch.bool) for k in CATEGORIES}
    for i, key in enumerate(("collision_terminal", "arrival_terminal")):
        masks[key][i] = True
        fields["terminated"][i] = True
        fields["reward"][i] = -50. if i == 0 else 10.
        fields["next_bounds"][i].zero_()
        fields["next_lateral_mask"][i] = False
    masks["danger_follow"][2:26] = True
    masks["precollision"][2:26] = True
    return dict(format=FORMAT, contract=data_contract(), data=fields, provenance={"synthetic": True},
                categories=masks, episode_id=torch.arange(size,dtype=torch.long)//8)


def test_sampler_reproduces_uniform_and_caps_disjoint_strata():
    state = synthetic()
    sampler = Sampler(state, 42)
    assert np.array_equal(sampler.draw(512)[0], np.random.default_rng(42).integers(64, size=512))
    sampler = Sampler(state, 42, {"collision_terminal": .01, "danger_follow": .2, "precollision": .2}, per_episode=1)
    first, allocations = sampler.draw(512)
    second, same = Sampler(state, 42, {"collision_terminal": .01, "danger_follow": .2, "precollision": .2},
                           per_episode=1).draw(512)
    assert np.array_equal(first,second)
    assert allocations == same == {"collision_terminal": 1, "danger_follow": 3, "precollision": 0}


def test_validate_dataset_rejects_invalid_execution_action_and_successor():
    original = synthetic()
    assert validate_dataset(original) == 64
    bad = deepcopy(original)
    bad["data"]["action"][8,1] = 6.
    with pytest.raises(ValueError, match="action"):
        validate_dataset(bad)
    bad = deepcopy(original)
    bad["data"]["next_actor_obs"][0,2] = .2
    with pytest.raises(ValueError, match="successor"):
        validate_dataset(bad)
    bad = deepcopy(original)
    bad["data"]["lateral_mask"][8] = False
    with pytest.raises(ValueError, match="clock"):
        validate_dataset(bad)


def test_frozen_actor_critic_updates_leave_policy_and_temperature_untouched():
    actor_path = Path("models_experiments/j2-65ef0e-DAgger4/actor.pt")
    if not actor_path.is_file():
        pytest.skip("Archived 65ef0e checkpoint is unavailable")
    trainer,_ = make_trainer(actor_path,"cpu",42)
    before = frozen_audit(trainer)
    state = synthetic()
    metrics = trainer.update_critic(state["data"])
    assert metrics["td_abs_max"] > 40
    assert frozen_audit(trainer) == before
    assert all(parameter.grad is None for parameter in trainer.actor.parameters())
    assert not trainer.actor_optimizer.state and not trainer.alpha_optimizer.state
    assert trainer.config == CONFIG


def test_archive_selection_rejects_eval_overlap_and_shadow_role():
    expert = dict(seed=46001, route="expert-route", source="expert", split="train")
    student = dict(seed=52001, route="student-route", source="student", split="train")
    rows = {"groups":{"expert-train":{"episodes":[expert]}, "student-train":{"episodes":[student]}}}
    assert [entry["source_label_file"] for entry in select_historical(rows,{"seed":[],"route":[]})] == [
        "samples.jsonl.gz","diagnostic.jsonl.gz"]
    with pytest.raises(ValueError,match="evaluation"):
        select_historical(rows,{"seed":[52001],"route":[]})
    with pytest.raises(ValueError,match="evaluation"):
        select_historical(rows,{"seed":[],"route":["expert-route"]})


def test_independent_ranking_gate_uses_state_pairs_and_requires_approval_artifact(tmp_path):
    truth={"seed": {key: {"soft": v} for key,v in zip(("a","b","c"), (1.,2.,3.))}}
    good={"seed": {key: {"min_q": v, "q1": v, "q2": v} for key,v in zip(("a","b","c"), (1.,2.,3.))}}
    bad={"seed": {key: {"min_q": v, "q1": v, "q2": v} for key,v in zip(("a","b","c"), (3.,2.,1.))}}
    assert _metrics(good,truth)["agree"]==3 and _metrics(good,truth)["mean_spearman"]==1.
    assert _paired_lower(good,bad,truth)["lower95"]==1.
    gate=tmp_path/"gate.json"
    gate.write_text('{"pass_gate":false}')
    assert read_selected(gate,tmp_path/"absent.pt") is None
