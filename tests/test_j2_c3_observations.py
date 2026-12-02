from copy import deepcopy
import json

import pytest
from scripts.j2_c3_score import panel, scalar_metrics
from scripts.j2_c3_validate import choose


def test_panel_fails_on_duplicate_common_random_numbers(tmp_path):
    state = {"id": "x", "case": {"route": "r"}, "prestate_sha256": "p", "sumo_xml_sha256": "s"}
    (tmp_path / "states.json").write_text(json.dumps([state]))
    branch = dict(id="x", label="keep", prestate_sha256="p", sumo_xml_sha256="s", scheme="dagger_sampled",
                  first_action_entropy_excluded=True, soft=1., env_sac_clock=.75, entropy=.25, draw=0)
    (tmp_path / "branches.jsonl").write_text((json.dumps(branch)+"\n")*2)
    with pytest.raises(ValueError, match="duplicate"):
        panel(tmp_path)


def test_all_tied_returns_exclude_top_and_rho():
    truth = {"s": {k: {"soft": 1.} for k in ("a", "b", "c")}}
    pred = {"s": {k: {"q1": 1., "q2": 1., "min_q": 1.} for k in truth["s"]}}
    m = scalar_metrics(pred,truth)
    assert m["top"] is None and m["rho"] is None
    assert m["mae"] == m["pair"] == 0.


def test_category_shortfall_fills_distinct_scenarios_without_using_q():
    states = [{"category":"common","id":str(i),"case":{"seed":i},"decision":{"actor":[0.]*139}}
              for i in range(80)]
    extra = deepcopy(states[0])
    extra["category"] = "rare"
    chosen = choose(states + [extra], ("rare", "common", "missing"))
    assert len(chosen) == len({r["case"]["seed"] for r in chosen}) == 80
    assert sum(s["category"] == "rare" for s in chosen) == 1


def test_route_wide_recovery_preserves_launched_states_and_budget():
    from collections import Counter
    from scripts.j2_c3_recovery import complete_panel
    rows = []
    for k, size in enumerate((12,12,12,11,11,11,11)):
        for _ in range(size):
            seed = len(rows)+1
            rows.append(dict(id=str(seed),category=str(k),case=dict(seed=seed,route=str(seed))))
    recovery = [dict(id=str(i),category="recovery",case=dict(seed=i,route=str(i))) for i in range(101,113)]
    panel = complete_panel(rows,recovery)
    assert panel[:2] == rows[:2] and len(panel) == 80
    assert set(Counter(s["category"] for s in panel).values()) == {10}
