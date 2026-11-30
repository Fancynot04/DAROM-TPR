"""O3->D3 homogeneous dual-Ego MASAC toolchain tests.

No formal training or 100-seed evaluation is started by these tests.
The short SUMO test exercises the training/checkpoint/evaluation pipeline.
"""

import json

import numpy as np
import pytest
import torch

from src.experiment_tracking import ActionWindow, EpisodeWindow, TrainingLog, atomic_write, checkpoint_due, evaluation_fingerprint, git_metadata, runtime_versions, sha256
from src.evaluation_metrics import (
    AgentMetrics,
    REFERENCE_COMMIT,
    aggregate,
    joint_record,
    lane_end_arrival_fields,
    wilson,
)
from src.evaluation_results import (
    EVALUATION_PROTOCOL_VERSION,
    validate_results,
    write_results,
)
from src.evaluation_results import ARCHIVED_AGENT_IDS as AGENT_IDS


METRIC_VERSION = "homogeneous-dual-ego-v1"


@pytest.fixture
def work(tmp_path):
    """Use pytest's isolated temporary directory, not historical tmp/ai data."""
    return tmp_path


def test_checkpoint_schedule_and_atomic_write(work):
    steps = (99_999, 100_000, 100_001, 200_000, 250_000)
    assert [
        s for s in steps if checkpoint_due(s, 250_000, 100_000)
    ] == [100_000, 200_000, 250_000]
    assert sum(
        checkpoint_due(s, 200_000, 100_000)
        for s in (100_000, 200_000)
    ) == 2

    path = work / "atomic"
    atomic_write(path, lambda f: f.write(b"valid"))

    def interrupted(stream):
        stream.write(b"broken")
        raise RuntimeError("interrupted")

    with pytest.raises(RuntimeError, match="interrupted"):
        atomic_write(path, interrupted)
    assert path.read_bytes() == b"valid"


def test_training_windows_and_log(work):
    assert AGENT_IDS == ("ego_1", "ego_2")
    window = ActionWindow(AGENT_IDS)
    window.observe(np.array([[1., -5.], [2., 0.]]), [1, 0])
    window.observe(np.array([[3., 0.], [2., 5.]]), [1, 1])
    row = window.result()

    assert row["ego_1_accel_mean"] == 2
    assert row["ego_1_accel_std"] == 1
    assert row["ego_1_lane_request_fraction"] == 0.5
    assert row["ego_2_valid_action_fraction"] == 0.5

    agents = {
        key: AgentMetrics().finish("Arrived", 50)
        for key in AGENT_IDS
    }
    rolling = EpisodeWindow()
    assert rolling.add(agents)["rolling_episodes"] == 1
    for _ in range(120):
        result = rolling.add(agents)
    assert result["rolling_episodes"] == 100
    assert result["joint_success_rate"] == 100

    log = TrainingLog(work / "train", tensorboard=True)
    try:
        log.write("episode", 42, **result)
        with pytest.raises(ValueError):
            log.write("update", 43, critic_loss=float("nan"))
    finally:
        log.close()

    events = [
        json.loads(line)
        for line in (work / "train/metrics.jsonl").read_text().splitlines()
    ]
    assert len(events) == 1
    assert events[0]["global_step"] == 42
    assert events[0]["policy"] == "exploration_training"
    assert list((work / "train/tb").glob("events*"))


def test_efficiency_and_wilson():
    m = AgentMetrics()
    for road, lane, post_road, post_lane in [
        ("E76", 2, "E76", 1),
        ("E76", 1, "E77", 0),
    ]:
        m.observe(
            dict(
                pre=dict(
                    speed=0.4,
                    acceleration=0,
                    time=1,
                    road=road,
                    lane=lane,
                    speed_mode=32,
                    request_direction=-1,
                ),
                post_time=1.1,
                post_acceleration=0,
                on_road=True,
                post_road=post_road,
                post_lane=post_lane,
                agent_step=True,
                emergency_stopping=False,
                depart_time=0.1,
            ),
            False,
        )

    row = m.finish("Arrived", 50)
    assert row["lane_change_requests"] == row["toward_requests"] == 2
    assert row["physical_lane_changes"] == 1
    assert row["physical_lane_change_valid_pairs"] == 1
    assert row["first_e77_lane"] == 0
    assert row["stopped_step_fraction"] == 1
    assert row["success_exit_time_s"] == 1
    assert wilson(0, 0)["ci95"] is None
    assert wilson(50, 100)["ci95"] == pytest.approx(
        [40.383153, 59.616847]
    )

    result = aggregate([row])
    assert result["success_rate_stats"]["denominator"] == 1
    assert result["first_e77_lane_distribution"]["0"]["denominator"] == 1


def fixture_report(checkpoint, seed=42, step=100_000, episodes=100,
                   protocol_version=EVALUATION_PROTOCOL_VERSION):
    """Synthetic but internally consistent evaluator output."""

    include_stalled = protocol_version >= 3
    records = []
    for index in range(episodes):
        agents = {}
        for key in AGENT_IDS:
            m = AgentMetrics()
            m.speed_modes.add(32)
            m.speeds = [10.0 + index % 2]
            m.jerks = [1.0]
            m.behavior_available = True
            m.first_e77_lane = 1
            m.steps = 2
            m.event_samples = 2
            m.braking_samples = 1
            agents[key] = m.finish(
                "Arrived" if index % 2 else "Collision", 50
            )
            if protocol_version >= 4:
                agents[key].update(lane_end_arrival_fields(agents[key]["raw_arrival"], False))
                agents[key]["lane_end_blocks"] = []

        records.append(
            dict(
                seed=200001 + index,
                global_steps=3,
                agent_steps_sum=4,
                per_agent=agents,
                joint=joint_record(agents, include_stalled=include_stalled),
            )
        )

    return dict(
        episodes=episodes,
        records=records,
        per_agent={
            key: aggregate([r["per_agent"][key] for r in records], include_stalled=include_stalled)
            for key in AGENT_IDS
        },
        joint=aggregate([r["joint"] for r in records], include_stalled=include_stalled),
        stochastic=False,
        training_step=step,
        training_seed=seed,
        seed_start=200001,
        checkpoint_sha256=sha256(checkpoint),
        reference_commit=REFERENCE_COMMIT,
        metric_version=METRIC_VERSION,
        evaluation_protocol_version=protocol_version,
        git=git_metadata(),
        evaluation_code_sha256=evaluation_fingerprint(),
        runtime_versions=runtime_versions(),
        environment={
            "actual_speed_modes": {key: [32] for key in AGENT_IDS},
        },
    )


@pytest.mark.parametrize("protocol_version", [2, 3])
def test_legacy_evaluation_report_remains_readable(work, protocol_version):
    checkpoint = work / "model.pt"
    torch.save({"global_step": 100_000}, checkpoint)
    summary = work / "summary.json"
    write_results(summary, fixture_report(checkpoint, episodes=2, protocol_version=protocol_version))
    joint = validate_results(summary)["joint"]
    assert ("stalled_rate" in joint) is (protocol_version == 3)
    assert joint["raw_arrival_rate"] == 50
    assert "lane_end_block_free_arrival_rate" not in joint
