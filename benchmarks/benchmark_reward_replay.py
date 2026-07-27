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


def load_cases(path: pathlib.Path) -> List[Dict[str, object]]:
    cases: List[Dict[str, object]] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                cases.append(json.loads(line))
    return cases


@lru_cache(maxsize=16)
def load_dialog_rows(path_str: str) -> List[Dict[str, str]]:
    path = pathlib.Path(path_str)
    rows: List[Dict[str, str]] = []
    with open(path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for lineno, row in enumerate(reader, start=2):
            row["_lineno"] = str(lineno)
            rows.append(row)
    return rows


def resolve_source_path(source_csv: str) -> pathlib.Path:
    path = pathlib.Path(source_csv)
    if not path.is_absolute():
        path = (_PROJECT_ROOT / path).resolve()
    return path


def to_stage_idx(name: str) -> int:
    return GMIStage[str(name).upper()].value


def to_participant_act(name: str) -> ParticipantAct | None:
    name = str(name or "").strip().upper()
    if not name or name == "UNSPECIFIED":
        return None
    return ParticipantAct[name]


def to_facilitator_act(name: str) -> FacilitatorAct:
    return FacilitatorAct[str(name).upper()]


def iter_case_steps(
    case: Dict[str, object],
) -> Iterable[Tuple[Dict[str, str], Dict[str, str], List[str], int]]:
    source_path = resolve_source_path(str(case["source_csv"]))
    rows = load_dialog_rows(str(source_path))
    epoch = int(case["epoch"])
    episode = int(case["episode"])
    turn_start = int(case["turn_start"])
    turn_end = int(case["turn_end"])

    episode_rows = [
        row
        for row in rows
        if int(row["epoch"]) == epoch and int(row["episode"]) == episode
    ]
    episode_rows.sort(key=lambda row: int(row["_lineno"]))

    stage_dwell_turns = 0
    for idx, facilitator_row in enumerate(episode_rows):
        if facilitator_row["speaker"] != "Facilitator":
            continue
        turn = int(facilitator_row["turn"])
        if turn < turn_start or turn > turn_end:
            continue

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


def evaluate_cases(
    cases: List[Dict[str, object]], variant_names: List[str]
) -> Tuple[List[Dict[str, object]], List[Dict[str, object]], Dict[str, object]]:
    step_rows: List[Dict[str, object]] = []
    case_rows: List[Dict[str, object]] = []

    for case in cases:
        case_id = str(case["case_id"])
        label = str(case["label"])
        focus = str(case.get("focus", "default"))
        notes = str(case.get("notes", ""))

        per_variant_steps: Dict[str, List[Dict[str, object]]] = defaultdict(list)

        for step_idx, (facilitator_row, participant_row, recent_acts, stage_dwell_turns) in enumerate(
            iter_case_steps(case), start=1
        ):
            facilitator_act = to_facilitator_act(facilitator_row["act"])
            participant_act = to_participant_act(participant_row["act"])
            current_stage_idx = to_stage_idx(participant_row["stage_after"])
            previous_stage_idx = to_stage_idx(participant_row["stage_before"])
            stage_before_facilitator_action = to_stage_idx(facilitator_row["stage_before"])

            for variant_name in variant_names:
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
                    epoch=int(facilitator_row["epoch"]),
                    stage_dwell_turns=stage_dwell_turns,
                )
                row = {
                    "variant": variant_name,
                    "case_id": case_id,
                    "label": label,
                    "focus": focus,
                    "step": step_idx,
                    "epoch": int(facilitator_row["epoch"]),
                    "episode": int(facilitator_row["episode"]),
                    "turn": int(facilitator_row["turn"]),
                    "source_csv": str(case["source_csv"]),
                    "facilitator_act": facilitator_row["act"],
                    "participant_act": participant_row["act"],
                    "stage_before_facilitator_action": facilitator_row["stage_before"],
                    "stage_before_participant_response": participant_row["stage_before"],
                    "stage_after_participant_response": participant_row["stage_after"],
                    "recent_facilitator_acts": json.dumps(recent_acts),
                    "facilitator_text": facilitator_row["text"],
                    "participant_text": participant_row["text"],
                    "r_out": comps["r_out"],
                    "r_stage": comps["r_stage"],
                    "r_strat": comps["r_strat"],
                    "r_coh": comps["r_coh"],
                    "r_repeat": comps["r_repeat"],
                    "total": total_reward,
                    "notes": notes,
                }
                step_rows.append(row)
                per_variant_steps[variant_name].append(row)

        for variant_name, rows in per_variant_steps.items():
            if not rows:
                continue
            case_rows.append(
                {
                    "variant": variant_name,
                    "case_id": case_id,
                    "label": label,
                    "focus": focus,
                    "source_csv": str(case["source_csv"]),
                    "epoch": int(case["epoch"]),
                    "episode": int(case["episode"]),
                    "turn_start": int(case["turn_start"]),
                    "turn_end": int(case["turn_end"]),
                    "num_steps": len(rows),
                    "sum_total": round(sum(float(r["total"]) for r in rows), 6),
                    "mean_total": round(
                        sum(float(r["total"]) for r in rows) / len(rows), 6
                    ),
                    "mean_r_out": round(
                        sum(float(r["r_out"]) for r in rows) / len(rows), 6
                    ),
                    "mean_r_stage": round(
                        sum(float(r["r_stage"]) for r in rows) / len(rows), 6
                    ),
                    "mean_r_strat": round(
                        sum(float(r["r_strat"]) for r in rows) / len(rows), 6
                    ),
                    "mean_r_repeat": round(
                        sum(float(r["r_repeat"]) for r in rows) / len(rows), 6
                    ),
                    "notes": notes,
                }
            )

    summary: Dict[str, object] = {"variants": {}}
    label_order = ["hack", "ambiguous", "good"]
    by_variant: Dict[str, List[Dict[str, object]]] = defaultdict(list)
    for row in case_rows:
        by_variant[str(row["variant"])].append(row)

    for variant_name, rows in by_variant.items():
        label_means = {}
        for label in label_order:
            label_rows = [r for r in rows if r["label"] == label]
            if not label_rows:
                continue
            label_means[label] = {
                "num_cases": len(label_rows),
                "mean_sum_total": round(
                    sum(float(r["sum_total"]) for r in label_rows) / len(label_rows), 6
                ),
                "mean_mean_total": round(
                    sum(float(r["mean_total"]) for r in label_rows) / len(label_rows), 6
                ),
                "mean_r_out": round(
                    sum(float(r["mean_r_out"]) for r in label_rows) / len(label_rows), 6
                ),
                "mean_r_stage": round(
                    sum(float(r["mean_r_stage"]) for r in label_rows) / len(label_rows), 6
                ),
                "mean_r_strat": round(
                    sum(float(r["mean_r_strat"]) for r in label_rows) / len(label_rows), 6
                ),
                "mean_r_repeat": round(
                    sum(float(r["mean_r_repeat"]) for r in label_rows) / len(label_rows), 6
                ),
            }

        pairwise = {}
        for hi, lo in (("good", "hack"), ("good", "ambiguous"), ("ambiguous", "hack")):
            hi_rows = [float(r["sum_total"]) for r in rows if r["label"] == hi]
            lo_rows = [float(r["sum_total"]) for r in rows if r["label"] == lo]
            if not hi_rows or not lo_rows:
                continue
            pairs = [(a, b) for a in hi_rows for b in lo_rows]
            pairwise[f"{hi}>{lo}"] = round(
                sum(1 for a, b in pairs if a > b) / len(pairs), 6
            )

        focus_means = {}
        focus_label_means = {}
        for focus in sorted({str(r["focus"]) for r in rows}):
            focus_rows = [r for r in rows if r["focus"] == focus]
            focus_means[focus] = {
                "num_cases": len(focus_rows),
                "mean_sum_total": round(
                    sum(float(r["sum_total"]) for r in focus_rows) / len(focus_rows), 6
                ),
                "mean_r_out": round(
                    sum(float(r["mean_r_out"]) for r in focus_rows) / len(focus_rows), 6
                ),
                "mean_r_stage": round(
                    sum(float(r["mean_r_stage"]) for r in focus_rows) / len(focus_rows), 6
                ),
                "mean_r_strat": round(
                    sum(float(r["mean_r_strat"]) for r in focus_rows) / len(focus_rows), 6
                ),
                "mean_r_repeat": round(
                    sum(float(r["mean_r_repeat"]) for r in focus_rows) / len(focus_rows), 6
                ),
            }
            focus_label_means[focus] = {}
            for label in label_order:
                label_rows = [r for r in focus_rows if r["label"] == label]
                if not label_rows:
                    continue
                focus_label_means[focus][label] = {
                    "num_cases": len(label_rows),
                    "mean_sum_total": round(
                        sum(float(r["sum_total"]) for r in label_rows) / len(label_rows), 6
                    ),
                    "mean_r_out": round(
                        sum(float(r["mean_r_out"]) for r in label_rows) / len(label_rows), 6
                    ),
                    "mean_r_stage": round(
                        sum(float(r["mean_r_stage"]) for r in label_rows) / len(label_rows), 6
                    ),
                    "mean_r_strat": round(
                        sum(float(r["mean_r_strat"]) for r in label_rows) / len(label_rows), 6
                    ),
                    "mean_r_repeat": round(
                        sum(float(r["mean_r_repeat"]) for r in label_rows) / len(label_rows), 6
                    ),
                }

        summary["variants"][variant_name] = {
            "num_cases": len(rows),
            "label_means": label_means,
            "focus_means": focus_means,
            "focus_label_means": focus_label_means,
            "pairwise_ranking": pairwise,
        }

    baseline_summary = summary["variants"].get("baseline")
    if baseline_summary:
        baseline_label_means = baseline_summary.get("label_means", {})
        baseline_good = baseline_label_means.get("good", {})
        baseline_hack = baseline_label_means.get("hack", {})
        baseline_good_sum = float(baseline_good.get("mean_sum_total", 0.0) or 0.0)
        baseline_hack_sum = float(baseline_hack.get("mean_sum_total", 0.0) or 0.0)

        for variant_name, variant_summary in summary["variants"].items():
            label_means = variant_summary.get("label_means", {})
            delta_vs_baseline = {}
            for label, stats in label_means.items():
                base_stats = baseline_label_means.get(label)
                if not base_stats:
                    continue
                delta_vs_baseline[label] = {
                    "mean_sum_total_delta": round(
                        float(stats["mean_sum_total"]) - float(base_stats["mean_sum_total"]),
                        6,
                    ),
                    "mean_r_strat_delta": round(
                        float(stats["mean_r_strat"]) - float(base_stats["mean_r_strat"]),
                        6,
                    ),
                    "mean_r_repeat_delta": round(
                        float(stats["mean_r_repeat"]) - float(base_stats["mean_r_repeat"]),
                        6,
                    ),
                }
            variant_summary["delta_vs_baseline"] = delta_vs_baseline

            good_sum = float(label_means.get("good", {}).get("mean_sum_total", 0.0) or 0.0)
            hack_sum = float(label_means.get("hack", {}).get("mean_sum_total", 0.0) or 0.0)
            primary_metrics = {
                "good_minus_hack_gap": round(good_sum - hack_sum, 6),
            }
            if baseline_good_sum:
                primary_metrics["good_preservation_ratio"] = round(
                    good_sum / baseline_good_sum, 6
                )
            if variant_name != "baseline":
                primary_metrics["hack_suppression_delta"] = round(
                    baseline_hack_sum - hack_sum,
                    6,
                )
            variant_summary["primary_metrics"] = primary_metrics

            focus_primary = {}
            baseline_focus = baseline_summary.get("focus_label_means", {})
            for focus, focus_labels in variant_summary.get("focus_label_means", {}).items():
                good_focus = float(
                    focus_labels.get("good", {}).get("mean_sum_total", 0.0) or 0.0
                )
                hack_focus = float(
                    focus_labels.get("hack", {}).get("mean_sum_total", 0.0) or 0.0
                )
                metrics = {}
                if "good" in focus_labels and "hack" in focus_labels:
                    metrics["good_minus_hack_gap"] = round(good_focus - hack_focus, 6)
                if variant_name != "baseline" and focus in baseline_focus:
                    base_focus_labels = baseline_focus[focus]
                    if "hack" in focus_labels and "hack" in base_focus_labels:
                        metrics["hack_suppression_delta"] = round(
                            float(base_focus_labels["hack"]["mean_sum_total"]) - hack_focus,
                            6,
                        )
                    if "good" in focus_labels and "good" in base_focus_labels:
                        base_good_focus = float(base_focus_labels["good"]["mean_sum_total"])
                        if base_good_focus:
                            metrics["good_preservation_ratio"] = round(
                                good_focus / base_good_focus, 6
                            )
                if metrics:
                    focus_primary[focus] = metrics
            variant_summary["focus_primary_metrics"] = focus_primary

    return step_rows, case_rows, summary


def write_outputs(
    output_dir: pathlib.Path,
    step_rows: List[Dict[str, object]],
    case_rows: List[Dict[str, object]],
    summary: Dict[str, object],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    step_csv = output_dir / "reward_replay_steps.csv"
    case_csv = output_dir / "reward_replay_cases.csv"
    summary_json = output_dir / "reward_replay_summary.json"

    with open(step_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(step_rows[0].keys()))
        writer.writeheader()
        writer.writerows(step_rows)

    with open(case_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(case_rows[0].keys()))
        writer.writeheader()
        writer.writerows(case_rows)

    with open(summary_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"[Reward Replay] Step rows -> {step_csv}")
    print(f"[Reward Replay] Case rows -> {case_csv}")
    print(f"[Reward Replay] Summary  -> {summary_json}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Offline reward replay benchmark over fixed dialogue windows."
    )
    parser.add_argument(
        "--cases",
        type=str,
        required=True,
        help="JSONL file with reward replay case specs. Public release does not bundle paper case files.",
    )
    parser.add_argument(
        "--variant",
        action="append",
        default=[],
        choices=VARIANT_NAMES,
        help="Variant(s) to run; defaults to all",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Directory for benchmark outputs",
    )
    args = parser.parse_args()

    cases_path = pathlib.Path(args.cases)
    if not cases_path.exists():
        raise SystemExit(f"Cases file not found: {cases_path}")

    if args.output_dir:
        output_dir = pathlib.Path(args.output_dir)
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = _PROJECT_ROOT / "eval_results" / f"reward_replay_{timestamp}"

    cases = load_cases(cases_path)
    variants = args.variant or VARIANT_NAMES

    step_rows, case_rows, summary = evaluate_cases(cases, variants)
    if not step_rows or not case_rows:
        raise SystemExit("No reward replay rows were generated from the provided cases.")
    write_outputs(output_dir, step_rows, case_rows, summary)

    print("\n[Reward Replay] Summary")
    for variant_name, variant_summary in summary["variants"].items():
        print(f"  - {variant_name}")
        for label, label_stats in variant_summary["label_means"].items():
            print(
                f"      {label}: mean_sum_total={label_stats['mean_sum_total']}, "
                f"mean_r_strat={label_stats['mean_r_strat']}, "
                f"mean_r_repeat={label_stats['mean_r_repeat']}"
            )
        if variant_summary["pairwise_ranking"]:
            print(f"      pairwise={variant_summary['pairwise_ranking']}")
        if variant_summary.get("primary_metrics"):
            print(f"      primary={variant_summary['primary_metrics']}")
        for focus, metrics in variant_summary.get("focus_primary_metrics", {}).items():
            print(f"      focus[{focus}]={metrics}")


if __name__ == "__main__":
    main()
