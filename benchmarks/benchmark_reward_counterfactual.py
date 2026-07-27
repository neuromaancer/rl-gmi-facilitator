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
from typing import Dict, List, Tuple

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
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


@lru_cache(maxsize=16)
def load_dialog_rows(path_str: str) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    with open(path_str, encoding="utf-8") as f:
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


def get_case_context(case: Dict[str, object]) -> Tuple[Dict[str, str], Dict[str, str], List[str], int]:
    source_path = resolve_source_path(str(case["source_csv"]))
    rows = load_dialog_rows(str(source_path))
    epoch = int(case["epoch"])
    episode = int(case["episode"])
    turn = int(case["turn"])

    episode_rows = [
        row
        for row in rows
        if int(row["epoch"]) == epoch and int(row["episode"]) == episode
    ]
    episode_rows.sort(key=lambda row: int(row["_lineno"]))

    facilitator_row = next(
        row
        for row in episode_rows
        if row["speaker"] == "Facilitator" and int(row["turn"]) == turn
    )
    participant_row = next(
        row
        for row in episode_rows
        if row["speaker"] != "Facilitator" and int(row["turn"]) == turn
    )
    recent_facilitator_acts = [
        row["act"]
        for row in episode_rows
        if row["speaker"] == "Facilitator"
        and int(row["_lineno"]) < int(facilitator_row["_lineno"])
    ][-10:]
    stage_dwell_turns = 0
    for idx, row in enumerate(episode_rows):
        if row["speaker"] != "Facilitator":
            continue
        row_turn = int(row["turn"])
        next_participant = next(
            (
                next_row
                for next_row in episode_rows[idx + 1 :]
                if int(next_row["turn"]) == row_turn and next_row["speaker"] != "Facilitator"
            ),
            None,
        )
        if next_participant is None:
            continue
        current_stage_idx = to_stage_idx(next_participant["stage_after"])
        previous_stage_idx = to_stage_idx(next_participant["stage_before"])
        if current_stage_idx == previous_stage_idx:
            stage_dwell_turns += 1
        else:
            stage_dwell_turns = 0
        if row_turn == turn:
            break
    return facilitator_row, participant_row, recent_facilitator_acts, stage_dwell_turns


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
        candidate_acts = [str(act) for act in case["candidate_acts"]]

        facilitator_row, participant_row, recent_acts, stage_dwell_turns = get_case_context(case)
        actual_act = facilitator_row["act"]
        participant_act = to_participant_act(participant_row["act"])
        current_stage_idx = to_stage_idx(participant_row["stage_after"])
        previous_stage_idx = to_stage_idx(participant_row["stage_before"])
        stage_before_facilitator_action = to_stage_idx(facilitator_row["stage_before"])

        for variant_name in variant_names:
            candidate_results = []
            stage_params = apply_reward_profile(BASE_STAGE_PARAMS, variant_name)
            for candidate_act_name in candidate_acts:
                total_reward, comps = calculate_reward(
                    participant_utterance=participant_row["text"],
                    participant_act_enum=participant_act,
                    facilitator_act_enum=to_facilitator_act(candidate_act_name),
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
                    "source_csv": str(case["source_csv"]),
                    "epoch": int(case["epoch"]),
                    "episode": int(case["episode"]),
                    "turn": int(case["turn"]),
                    "actual_facilitator_act": actual_act,
                    "candidate_act": candidate_act_name,
                    "is_actual_act": candidate_act_name == actual_act,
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
                candidate_results.append(row)

            ranked = sorted(candidate_results, key=lambda row: float(row["total"]), reverse=True)
            best = ranked[0]
            actual = next(row for row in ranked if row["candidate_act"] == actual_act)
            actual_rank = next(
                idx for idx, row in enumerate(ranked, start=1) if row["candidate_act"] == actual_act
            )

            case_rows.append(
                {
                    "variant": variant_name,
                    "case_id": case_id,
                    "label": label,
                    "focus": focus,
                    "source_csv": str(case["source_csv"]),
                    "epoch": int(case["epoch"]),
                    "episode": int(case["episode"]),
                    "turn": int(case["turn"]),
                    "actual_facilitator_act": actual_act,
                    "best_act": best["candidate_act"],
                    "actual_rank": actual_rank,
                    "num_candidates": len(candidate_results),
                    "actual_total": round(float(actual["total"]), 6),
                    "best_total": round(float(best["total"]), 6),
                    "best_minus_actual": round(float(best["total"]) - float(actual["total"]), 6),
                    "participant_act": participant_row["act"],
                    "stage_before_participant_response": participant_row["stage_before"],
                    "stage_after_participant_response": participant_row["stage_after"],
                    "notes": notes,
                }
            )

    summary: Dict[str, object] = {"variants": {}}
    by_variant: Dict[str, List[Dict[str, object]]] = defaultdict(list)
    for row in case_rows:
        by_variant[str(row["variant"])].append(row)

    for variant_name, rows in by_variant.items():
        label_stats = {}
        for label in sorted({str(r["label"]) for r in rows}):
            label_rows = [r for r in rows if r["label"] == label]
            label_stats[label] = {
                "num_cases": len(label_rows),
                "mean_actual_rank": round(
                    sum(float(r["actual_rank"]) for r in label_rows) / len(label_rows), 6
                ),
                "actual_best_rate": round(
                    sum(1 for r in label_rows if int(r["actual_rank"]) == 1) / len(label_rows), 6
                ),
                "actual_top2_rate": round(
                    sum(1 for r in label_rows if int(r["actual_rank"]) <= 2) / len(label_rows), 6
                ),
                "mean_best_minus_actual": round(
                    sum(float(r["best_minus_actual"]) for r in label_rows) / len(label_rows), 6
                ),
            }

        focus_stats = {}
        for focus in sorted({str(r["focus"]) for r in rows}):
            focus_rows = [r for r in rows if r["focus"] == focus]
            focus_stats[focus] = {
                "num_cases": len(focus_rows),
                "mean_actual_rank": round(
                    sum(float(r["actual_rank"]) for r in focus_rows) / len(focus_rows), 6
                ),
                "actual_best_rate": round(
                    sum(1 for r in focus_rows if int(r["actual_rank"]) == 1) / len(focus_rows), 6
                ),
                "mean_best_minus_actual": round(
                    sum(float(r["best_minus_actual"]) for r in focus_rows) / len(focus_rows), 6
                ),
            }

        summary["variants"][variant_name] = {
            "num_cases": len(rows),
            "label_stats": label_stats,
            "focus_stats": focus_stats,
        }

    return step_rows, case_rows, summary


def write_outputs(
    output_dir: pathlib.Path,
    step_rows: List[Dict[str, object]],
    case_rows: List[Dict[str, object]],
    summary: Dict[str, object],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    step_csv = output_dir / "reward_counterfactual_steps.csv"
    case_csv = output_dir / "reward_counterfactual_cases.csv"
    summary_json = output_dir / "reward_counterfactual_summary.json"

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

    print(f"[Reward Counterfactual] Step rows -> {step_csv}")
    print(f"[Reward Counterfactual] Case rows -> {case_csv}")
    print(f"[Reward Counterfactual] Summary  -> {summary_json}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Offline counterfactual reward benchmark over fixed facilitator acts."
    )
    parser.add_argument(
        "--cases",
        type=str,
        required=True,
        help="JSONL file with counterfactual case specs. Public release does not bundle paper case files.",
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
        output_dir = _PROJECT_ROOT / "eval_results" / f"reward_counterfactual_{timestamp}"

    cases = load_cases(cases_path)
    variants = args.variant or VARIANT_NAMES

    step_rows, case_rows, summary = evaluate_cases(cases, variants)
    if not step_rows or not case_rows:
        raise SystemExit("No counterfactual rows were generated from the provided cases.")
    write_outputs(output_dir, step_rows, case_rows, summary)

    print("\n[Reward Counterfactual] Summary")
    for variant_name, variant_summary in summary["variants"].items():
        print(f"  - {variant_name}")
        for label, stats in variant_summary["label_stats"].items():
            print(
                f"      {label}: mean_actual_rank={stats['mean_actual_rank']}, "
                f"actual_best_rate={stats['actual_best_rate']}, "
                f"mean_best_minus_actual={stats['mean_best_minus_actual']}"
            )
        for focus, stats in variant_summary["focus_stats"].items():
            print(
                f"      focus[{focus}]: mean_actual_rank={stats['mean_actual_rank']}, "
                f"actual_best_rate={stats['actual_best_rate']}"
            )


if __name__ == "__main__":
    main()
