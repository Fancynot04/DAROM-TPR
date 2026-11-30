"""Export an archived J2 evaluation for the trajectory dashboard."""

import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile


def read_json(path):
    return json.loads(path.read_text())


def encode(row):
    return json.dumps(row, separators=(",", ":"), allow_nan=False).encode()


def position(ego):
    return {"xy_m": ego["xy_m"]} if ego else None


def episode_transitions(folder):
    (trajectory,) = folder.glob("driving/episode-*/trajectory.jsonl.gz")
    with gzip.open(trajectory, "rt", encoding="utf-8") as stream, (folder / "steps.jsonl").open() as log:
        before = json.loads(next(stream))
        for step_index, line in enumerate(log):
            step = json.loads(line)
            outcome = before.get("step_outcome")
            terminal = step["terminal_reason"]
            advanced = not step["pre_step_terminal"]
            if (step["agent_step"] != step_index or before["active_step"] != step_index
                    or before["time"] != step["time"] or not outcome
                    or outcome["terminal_reason"] != terminal or outcome["advanced"] != advanced):
                raise ValueError(f"Step and driving frame differ in {folder}, step {step_index}")
            after = json.loads(next(stream)) if advanced else None
            metrics = step["control"]
            if advanced and (after["active_step"] != step_index + 1 or after["time"] != metrics["post_time"]):
                raise ValueError(f"Unexpected post-step frame in {folder}, step {step_index}")
            pre_ego = before["ego"]
            post_ego = after["ego"] if after else None
            control = {}
            front = before["lanes"].get("current", {}).get("front") or ()
            gaps = [neighbor["net_gap_m"] for neighbor in front if neighbor["net_gap_m"] is not None]
            control["leader_gap_m"] = min(gaps, default=None)
            if advanced:
                intent = step["intent"]
                target = intent.get("submitted_target_lane") if intent else None
                metrics["pre"]["request_direction"] = target - pre_ego["lane"] if target is not None else 0
                control.update(requested_acceleration_mps2=step["raw_action"][0],
                               commanded_acceleration_mps2=before["action"]["acceleration_command_mps2"],
                               post_speed_mps=post_ego["speed_mps"] if post_ego else None)
            yield {
                "metrics": metrics, "control": control, "action": step["raw_action"], "terminal": terminal,
                "pre_position": position(pre_ego), "post_position": position(post_ego),
                "remaining_goal_distance_m": post_ego["distance_d3_entry_m"] if post_ego else None,
                "signed_min_lane_changes": pre_ego["min_lane_changes_signed"],
                "lane_changes": step["events"], "components": step["reward_components"], "reward": step["reward"],
            }
            before = after
        if next(stream, None) is not None or (before and before.get("step_outcome") is not None):
            raise ValueError(f"Unmatched driving frames in {folder}")


def export_bundle(evaluation, output):
    folders = sorted((path for path in evaluation.iterdir() if path.name.isdecimal()), key=lambda p: int(p.name))
    if not folders:
        raise ValueError(f"No evaluation episodes in {evaluation}")
    first = read_json(folders[0] / "summary.json")
    checkpoint = Path(first["checkpoint"]).resolve()
    training = read_json(checkpoint.parent / "config.json")["contract"]
    step, variant = first["progress"]["steps"], first["variant"]
    dt, gamma = first["runtime"]["step_s"], first["sac"]["gamma"]
    trace = io.BytesIO()
    records = []
    total = 0
    with gzip.GzipFile(fileobj=trace, mode="wb", compresslevel=5, mtime=0) as compressed:
        for number, folder in enumerate(folders, 1):
            summary = read_json(folder / "summary.json")
            seed = int(folder.name)
            if (summary["progress"]["steps"] != step or summary["variant"] != variant
                    or summary["runtime"]["seed"] != seed or summary["runtime"]["step_s"] != dt
                    or Path(summary["checkpoint"]).resolve() != checkpoint or summary["sac"]["gamma"] != gamma
                    or summary["team_reward"] != 0):
                raise ValueError(f"Mixed evaluation configuration in {folder}")
            common = {"seed": seed, "episode": number}
            compressed.write(encode({**common, "event": "reset", "global_step": total}) + b"\n")
            observed_terminals = []
            for index, ego in enumerate(episode_transitions(folder), 1):
                total += 1
                if ego["terminal"] is not None:
                    observed_terminals.append(ego["terminal"])
                row = {**common, "event": "step", "global_step": total, "step": index,
                       "egos": {"ego": ego}, "team_reward": 0}
                compressed.write(encode(row) + b"\n")
            expected_steps = summary["episode_steps"] + summary["pre_step_terminals"]
            if index != expected_steps or observed_terminals != [summary["terminal_reason"]]:
                raise ValueError(f"Episode summary differs from step log in {folder}")
            records.append({"seed": seed, "global_steps": index, "team_reward": 0,
                            "outcomes": {"ego": summary["terminal_reason"]},
                            "rewards": {"ego": summary["episode_reward"]},
                            "reward_components": {"ego": summary["reward_components"]}})
    binary = trace.getvalue()
    with checkpoint.open("rb") as stream:
        checkpoint_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    report = {
        "variant": variant, "training_step": step, "training_seed": training["train_seed"],
        "checkpoint_sha256": checkpoint_hash, "trainer_config": {"gamma": gamma},
        "environment": {"step_length_s": dt, "agent_ids": ["ego"]},
        "episodes": len(records), "seed_start": records[0]["seed"], "global_steps": total, "records": records,
        "source": {"evaluation_directory": str(evaluation.resolve()), "checkpoint": str(checkpoint)},
        "trajectory": {"format": "j2-single-ego-eval-jsonl-gzip-v1", "file": "eval_trajectory.jsonl.gz",
                       "sha256": hashlib.sha256(binary).hexdigest(), "episodes": len(records), "step_records": total},
    }
    table = io.StringIO()
    writer = csv.writer(table)
    writer.writerow(("seed", "terminal_reason", "step_records", "episode_reward"))
    writer.writerows((r["seed"], r["outcomes"]["ego"], r["global_steps"], r["rewards"]["ego"]) for r in records)
    with tarfile.open(fileobj=output, mode="w|") as bundle:
        for name, data in (("eval_trajectory.jsonl.gz", binary), ("summary.json", encode(report)),
                           ("episodes.csv", table.getvalue().encode())):
            member = tarfile.TarInfo(name)
            member.size = len(data)
            bundle.addfile(member, io.BytesIO(data))


if __name__ == "__main__":
    export_bundle(Path(sys.argv[1]).resolve(), sys.stdout.buffer)
