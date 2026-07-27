#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import pathlib
import sys
from collections import defaultdict
from datetime import datetime
from functools import lru_cache
from typing import Dict, Iterable, List, Tuple

_PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PROJECT_ROOT / "src"))
sys.path.insert(0, str(_PROJECT_ROOT))

from gmit.agents.taxonomy import ParticipantAct, FacilitatorAct
from gmit.env.reward import (
    BASE_REWARD_PROFILE,
    GMIStage,
    apply_reward_profile,
    available_reward_profiles,
    calculate_reward,
)


BASE_STAGE_PARAMS = {
    "alpha": 1.0,
    "beta": 0.4,
    "beta_floor": 0.15,
    "beta_anneal_end_epoch": 20,
    "repeat_delta": 0.05,
}
BASE_COHESION_PARAMS = {"gamma_coh": 1.0}
VARIANT_NAMES = list(available_reward_profiles())


def resolve_run_ref(ref: str) -> pathlib.Path:
    p = pathlib.Path(ref)
    if p.exists():
        return p

    if ref.isdigit():
        candidates = [
            _PROJECT_ROOT / "experiments" / f"job_{ref}" / "results" / "dialog_acts.csv",
            _PROJECT_ROOT / "experiments" / ref / "results" / "dialog_acts.csv",
        ]
        for candidate in candidates:
            if candidate.exists():
                return candidate

    candidate = _PROJECT_ROOT / ref
    if candidate.exists():
        return candidate

    raise SystemExit(f"Could not resolve run ref: {ref}")


@lru_cache(maxsize=32)
def load_dialog_rows(path_str: str) -> List[Dict[str, str]]:
    path = pathlib.Path(path_str)
    rows: List[Dict[str, str]] = []
    with open(path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for lineno, row in enumerate(reader, start=2):
            row["_lineno"] = str(lineno)
            rows.append(row)
    return rows


def to_stage_idx(name: str) -> int:
    return GMIStage[str(name).upper()].value


def to_participant_act(name: str) -> ParticipantAct | None:
    name = str(name or "").strip().upper()
    if not name or name == "UNSPECIFIED":
        return None
    return ParticipantAct[name]


def to_facilitator_act(name: str) -> FacilitatorAct:
    return FacilitatorAct[str(name).upper()]


def iter_reward_steps(
    rows: List[Dict[str, str]],
    epochs: set[int] | None = None,
) -> Iterable[Tuple[Dict[str, str], Dict[str, str], List[str], int]]:
    groups: Dict[Tuple[int, int], List[Dict[str, str]]] = defaultdict(list)
    for row in rows:
        epoch = int(row["epoch"])
        if epochs is not None and epoch not in epochs:
            continue
        episode = int(row["episode"])
        groups[(epoch, episode)].append(row)

    for (_epoch, _episode), episode_rows in sorted(groups.items()):
        episode_rows.sort(key=lambda row: int(row["_lineno"]))
        stage_dwell_turns = 0
        for idx, facilitator_row in enumerate(episode_rows):
            if facilitator_row["speaker"] != "Facilitator":
                continue

            turn = int(facilitator_row["turn"])
            participant_row = None
            for next_row in episode_rows[idx + 1 :]:
                if int(next_row["turn"]) != turn:
                    break
                if next_row["speaker"] != "Facilitator":
                    participant_row = next_row
                    break
            if participant_row is None:
                continue

            recent_facilitator_acts = [
                row["act"]
                for row in episode_rows
                if row["speaker"] == "Facilitator"
                and int(row["_lineno"]) < int(facilitator_row["_lineno"])
            ][-10:]

            current_stage_idx = to_stage_idx(participant_row["stage_after"])
            previous_stage_idx = to_stage_idx(participant_row["stage_before"])
            if current_stage_idx == previous_stage_idx:
                stage_dwell_turns += 1
            else:
                stage_dwell_turns = 0

            yield facilitator_row, participant_row, recent_facilitator_acts, stage_dwell_turns


def evaluate_run(
    run_csv: pathlib.Path,
    variants: List[str],
    latest_only: bool = False,
) -> Tuple[List[Dict[str, object]], List[Dict[str, object]], Dict[str, object]]:
    rows = load_dialog_rows(str(run_csv))
    if not rows:
        raise SystemExit(f"No rows found in {run_csv}")

    selected_epochs = None
    if latest_only:
        selected_epochs = {max(int(r["epoch"]) for r in rows)}

    step_rows: List[Dict[str, object]] = []
    epoch_rows: List[Dict[str, object]] = []

    run_id = run_csv.parts[-3] if len(run_csv.parts) >= 3 else run_csv.stem
    per_variant_epoch_rows: Dict[Tuple[str, int], List[Dict[str, object]]] = defaultdict(list)

    for facilitator_row, participant_row, recent_acts, stage_dwell_turns in iter_reward_steps(rows, selected_epochs):
        facilitator_act = to_facilitator_act(facilitator_row["act"])
        participant_act = to_participant_act(participant_row["act"])
        current_stage_idx = to_stage_idx(participant_row["stage_after"])
        previous_stage_idx = to_stage_idx(participant_row["stage_before"])
        stage_before_facilitator_action = to_stage_idx(facilitator_row["stage_before"])
        epoch = int(facilitator_row["epoch"])
        episode = int(facilitator_row["episode"])
        turn = int(facilitator_row["turn"])

        for variant_name in variants:
            stage_params = apply_reward_profile(BASE_STAGE_PARAMS, variant_name)
            total_reward, comps = calculate_reward(
                participant_utterance=participant_row["text"],
                participant_act_enum=participant_act,
                facilitator_act_enum=facilitator_act,
                current_stage_idx=current_stage_idx,
                previous_stage_idx=previous_stage_idx,
                stage_before_facilitator_action=stage_before_facilitator_action,
                stage_params=stage_params,
                cohesion_params=BASE_COHESION_PARAMS,
                recent_facilitator_acts=recent_acts,
                epoch=epoch,
                stage_dwell_turns=stage_dwell_turns,
            )

            row = {
                "run_id": run_id,
                "source_csv": str(run_csv.relative_to(_PROJECT_ROOT)),
                "variant": variant_name,
                "epoch": epoch,
                "episode": episode,
                "turn": turn,
                "facilitator_act": facilitator_row["act"],
                "participant_act": participant_row["act"],
                "stage_before_facilitator_action": facilitator_row["stage_before"],
                "stage_before_participant_response": participant_row["stage_before"],
                "stage_after_participant_response": participant_row["stage_after"],
                "recent_facilitator_acts": json.dumps(recent_acts),
                "r_out": comps["r_out"],
                "r_stage": comps["r_stage"],
                "r_strat": comps["r_strat"],
                "r_coh": comps["r_coh"],
                "r_repeat": comps["r_repeat"],
                "total": total_reward,
            }
            step_rows.append(row)
            per_variant_epoch_rows[(variant_name, epoch)].append(row)

    for (variant_name, epoch), erows in sorted(per_variant_epoch_rows.items()):
        epoch_rows.append(
            {
                "run_id": run_id,
                "source_csv": str(run_csv.relative_to(_PROJECT_ROOT)),
                "variant": variant_name,
                "epoch": epoch,
                "num_steps": len(erows),
                "mean_total": round(sum(float(r["total"]) for r in erows) / len(erows), 6),
                "mean_r_out": round(sum(float(r["r_out"]) for r in erows) / len(erows), 6),
                "mean_r_stage": round(sum(float(r["r_stage"]) for r in erows) / len(erows), 6),
                "mean_r_strat": round(sum(float(r["r_strat"]) for r in erows) / len(erows), 6),
                "mean_r_repeat": round(sum(float(r["r_repeat"]) for r in erows) / len(erows), 6),
            }
        )

    summary: Dict[str, object] = {"run_id": run_id, "source_csv": str(run_csv.relative_to(_PROJECT_ROOT)), "variants": {}}
    by_variant: Dict[str, List[Dict[str, object]]] = defaultdict(list)
    for row in epoch_rows:
        by_variant[str(row["variant"])].append(row)

    baseline_latest = None
    if BASE_REWARD_PROFILE in by_variant:
        base_rows = sorted(by_variant[BASE_REWARD_PROFILE], key=lambda r: int(r["epoch"]))
        if base_rows:
            baseline_latest = base_rows[-1]

    for variant_name, vrows in by_variant.items():
        ordered = sorted(vrows, key=lambda r: int(r["epoch"]))
        latest = ordered[-1]
        item = {
            "num_epochs": len(ordered),
            "latest_epoch": int(latest["epoch"]),
            "latest_mean_total": float(latest["mean_total"]),
            "latest_mean_r_out": float(latest["mean_r_out"]),
            "latest_mean_r_stage": float(latest["mean_r_stage"]),
            "latest_mean_r_strat": float(latest["mean_r_strat"]),
            "latest_mean_r_repeat": float(latest["mean_r_repeat"]),
            "all_epoch_means": {
                "mean_total": round(sum(float(r["mean_total"]) for r in ordered) / len(ordered), 6),
                "mean_r_out": round(sum(float(r["mean_r_out"]) for r in ordered) / len(ordered), 6),
                "mean_r_stage": round(sum(float(r["mean_r_stage"]) for r in ordered) / len(ordered), 6),
                "mean_r_strat": round(sum(float(r["mean_r_strat"]) for r in ordered) / len(ordered), 6),
                "mean_r_repeat": round(sum(float(r["mean_r_repeat"]) for r in ordered) / len(ordered), 6),
            },
        }
        if baseline_latest and variant_name != BASE_REWARD_PROFILE:
            item["delta_vs_baseline_latest"] = {
                "mean_total_delta": round(float(latest["mean_total"]) - float(baseline_latest["mean_total"]), 6),
                "mean_r_out_delta": round(float(latest["mean_r_out"]) - float(baseline_latest["mean_r_out"]), 6),
                "mean_r_stage_delta": round(float(latest["mean_r_stage"]) - float(baseline_latest["mean_r_stage"]), 6),
                "mean_r_strat_delta": round(float(latest["mean_r_strat"]) - float(baseline_latest["mean_r_strat"]), 6),
                "mean_r_repeat_delta": round(float(latest["mean_r_repeat"]) - float(baseline_latest["mean_r_repeat"]), 6),
            }
        summary["variants"][variant_name] = item

    return step_rows, epoch_rows, summary


def write_outputs(
    output_dir: pathlib.Path,
    step_rows: List[Dict[str, object]],
    epoch_rows: List[Dict[str, object]],
    summary: Dict[str, object],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    step_csv = output_dir / "reward_rescore_steps.csv"
    epoch_csv = output_dir / "reward_rescore_epochs.csv"
    summary_json = output_dir / "reward_rescore_summary.json"

    with open(step_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(step_rows[0].keys()))
        writer.writeheader()
        writer.writerows(step_rows)

    with open(epoch_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(epoch_rows[0].keys()))
        writer.writeheader()
        writer.writerows(epoch_rows)

    with open(summary_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"[Reward Rescore] Step rows -> {step_csv}")
    print(f"[Reward Rescore] Epoch rows -> {epoch_csv}")
    print(f"[Reward Rescore] Summary   -> {summary_json}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Offline reward-profile rescore over real dialogue_acts.csv runs."
    )
    parser.add_argument("runs", nargs="+", help="Job IDs, experiment dirs, or dialogue_acts.csv paths")
    parser.add_argument(
        "--variant",
        action="append",
        default=[],
        choices=VARIANT_NAMES,
        help="Variant(s) to run; defaults to baseline + transition_aware_v3",
    )
    parser.add_argument(
        "--latest-only",
        action="store_true",
        help="Only rescore the latest epoch found in each run",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Directory for outputs; defaults to eval_results/reward_rescore_<timestamp>",
    )
    args = parser.parse_args()

    variants = args.variant or [BASE_REWARD_PROFILE, "transition_aware_v3"]

    if args.output_dir:
        output_dir = pathlib.Path(args.output_dir)
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = _PROJECT_ROOT / "eval_results" / f"reward_rescore_{timestamp}"

    all_step_rows: List[Dict[str, object]] = []
    all_epoch_rows: List[Dict[str, object]] = []
    all_summary: Dict[str, object] = {"runs": {}}

    for run_ref in args.runs:
        run_csv = resolve_run_ref(run_ref)
        step_rows, epoch_rows, summary = evaluate_run(run_csv, variants, latest_only=args.latest_only)
        all_step_rows.extend(step_rows)
        all_epoch_rows.extend(epoch_rows)
        all_summary["runs"][summary["run_id"]] = summary

    if not all_step_rows or not all_epoch_rows:
        raise SystemExit("No rescore rows were generated.")

    write_outputs(output_dir, all_step_rows, all_epoch_rows, all_summary)

    print("\n[Reward Rescore] Summary")
    for run_id, run_summary in all_summary["runs"].items():
        print(f"  - {run_id}")
        for variant_name, stats in run_summary["variants"].items():
            print(
                f"      {variant_name}:"
                f" latest_epoch={stats['latest_epoch']}"
                f" mean_total={stats['latest_mean_total']:+.4f}"
                f" r_out={stats['latest_mean_r_out']:+.4f}"
                f" r_stage={stats['latest_mean_r_stage']:+.4f}"
                f" r_strat={stats['latest_mean_r_strat']:+.4f}"
                f" r_repeat={stats['latest_mean_r_repeat']:+.4f}"
            )
            if "delta_vs_baseline_latest" in stats:
                print(f"        delta_vs_baseline={stats['delta_vs_baseline_latest']}")


if __name__ == "__main__":
    main()
