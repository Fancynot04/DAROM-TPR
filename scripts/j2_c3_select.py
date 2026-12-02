"""Lock one checkpoint per observation mode using only the two archived C2 splits."""
import argparse
from pathlib import Path
from statistics import mean

import torch

from scripts.j2_c2_evaluate import _dataset, _metrics, write
from scripts.j2_c3_train import MODES, REPLAY_SHA
from src.agents.j2_policy import J2TwinQ
from src.experiment_tracking import sha256
from src.j2_checkpoint import read_checkpoint
from src.j2_critic_pretrain import ACTOR_SHA256, NODES


@torch.inference_mode()
def predict(path, mode, step, states, truth):
    record = read_checkpoint(path)
    if (record["mode"], record["step"], record["dataset_sha256"], record["actor_file_sha256"],
        record["actor_updates"], record["alpha_updates"]) != (mode, step, REPLAY_SHA, ACTOR_SHA256, 0, 0):
        raise ValueError("Unexpected checkpoint provenance")
    critic = J2TwinQ(mode).eval()
    critic.load_state_dict(record["critic"])
    predictions = {}
    errors = []
    for ident, options in truth.items():
        frame = states[ident]["decision"]
        actions = torch.tensor([v["action"] for v in options.values()], dtype=torch.float32)
        live, actor = (torch.tensor(frame[k], dtype=torch.float32).expand(len(actions), -1)
                       for k in ("critic", "actor"))
        q1, q2 = critic(live, actions, actor)
        values = torch.minimum(q1, q2)
        predictions[ident] = {label: dict(q1=q1[i].item(), q2=q2[i].item(), min_q=values[i].item())
                              for i, label in enumerate(options)}
        errors.extend(values[i].item() - option["soft"] for i, option in enumerate(options.values()))
    metrics = _metrics(predictions, truth)
    metrics.update(mae=mean(map(abs, errors)), rmse=mean(x*x for x in errors)**.5, bias=mean(errors))
    return predictions, metrics


def select(traces, models, output):
    states, truth = {}, {}
    for split in ("known", "independent"):
        cases, values = _dataset(traces, split)
        if len(cases) != 20 or cases.keys() & states.keys():
            raise ValueError("Expected forty distinct C2 development states")
        states.update(cases)
        truth.update(values)
    output.mkdir(parents=True, exist_ok=False)
    selected = {}
    for mode in MODES:
        entries = []
        for step in (0, *NODES):
            path = models / mode / f"update-{step}.pt"
            predictions, metrics = predict(path, mode, step, states, truth)
            write(output / f"{mode}-{step}.json", dict(predictions=predictions, metrics=metrics))
            entries.append(dict(step=step, metrics=metrics, sha256=sha256(path), path=str(path.resolve())))
        selected[mode] = max(entries, key=lambda e: (e["metrics"].get("agree", 0),
                                                    e["metrics"].get("top_match", 0),
                                                    -e["metrics"]["mae"], -e["step"]))
    write(output / "selection.json", selected)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("traces", "models", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    select(args.traces, args.models, args.output)
