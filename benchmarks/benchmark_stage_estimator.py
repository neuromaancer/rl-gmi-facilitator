#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import pathlib
import sys
from collections import defaultdict
from datetime import datetime
from typing import Dict, List

_PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PROJECT_ROOT / "src"))
sys.path.insert(0, str(_PROJECT_ROOT))

from dotenv import load_dotenv

from gmit.env.reward import GMIStage
from gmit.env.stage_estimator import StageTransitionSmoother, parse_stage_response
from gmit.utils.llm_router import LLMRouter


def normalize_stage_list(value: object) -> List[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(v).upper() for v in value if str(v).strip()]
    text = str(value).strip()
    return [text.upper()] if text else []


def allowed_stages(
    row: Dict[str, object], *, expected_key: str, allowed_key: str
) -> List[str]:
    allowed = normalize_stage_list(row.get(allowed_key))
    if allowed:
        return allowed
    return [str(row[expected_key]).upper()]


def stage_in_allowed(pred_stage: str | None, allowed: List[str]) -> bool:
    return pred_stage is not None and pred_stage in allowed


def load_cases(path: pathlib.Path) -> Dict[str, List[Dict[str, object]]]:
    grouped: Dict[str, List[Dict[str, object]]] = defaultdict(list)
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            grouped[str(row["case_id"])].append(row)
    for rows in grouped.values():
        rows.sort(key=lambda r: int(r["step"]))
    return dict(sorted(grouped.items()))


def filter_cases(
    cases: Dict[str, List[Dict[str, object]]], case_ids: List[str]
) -> Dict[str, List[Dict[str, object]]]:
    if not case_ids:
        return cases
    wanted = {case_id.strip() for case_id in case_ids if case_id.strip()}
    return {case_id: rows for case_id, rows in cases.items() if case_id in wanted}


def load_stage_prompt(prompt_dir: pathlib.Path) -> str:
    prompt_path = prompt_dir / "gmi_stages" / "stage_classification_prompt.txt"
    return prompt_path.read_text(encoding="utf-8")


def render_prompt(template: str, *, theme: str, current_stage: str, history: str) -> str:
    return template.format(
        current_stage=current_stage,
        history=history,
        theme=theme,
        stage_names=", ".join([s.name for s in GMIStage]),
    )


def evaluate_cases(
    cases: Dict[str, List[Dict[str, object]]],
    *,
    llm: LLMRouter | None,
    prompt_template: str,
    mock_from_gold: bool,
    smoother_kwargs: Dict[str, int],
) -> List[Dict[str, object]]:
    results: List[Dict[str, object]] = []

    for case_id, steps in cases.items():
        smoother = StageTransitionSmoother(**smoother_kwargs)
        for row in steps:
            theme = str(row["theme"])
            expected_raw = str(row["expected_raw_stage"]).upper()
            expected_committed = str(row["expected_committed_stage"]).upper()
            allowed_raw = allowed_stages(
                row, expected_key="expected_raw_stage", allowed_key="allowed_raw_stages"
            )
            allowed_committed = allowed_stages(
                row,
                expected_key="expected_committed_stage",
                allowed_key="allowed_committed_stages",
            )
            current_stage_name = GMIStage(smoother.current_stage_idx).name
            prompt = render_prompt(
                prompt_template,
                theme=theme,
                current_stage=current_stage_name,
                history=str(row["history"]),
            )

            if mock_from_gold:
                response = expected_raw
            else:
                assert llm is not None
                response = llm.chat([{"role": "user", "content": prompt}], temperature=0.0)

            parsed_idx = parse_stage_response(response)
            committed_idx, diag = (
                smoother.current_stage_idx,
                {
                    "decision": "parse_failed",
                    "pending_stage": (
                        GMIStage(smoother.pending_stage).name
                        if smoother.pending_stage is not None
                        else None
                    ),
                    "support_count": 0,
                    "support_threshold": None,
                    "dwell_turns": smoother.turns_in_current_stage,
                },
            )
            if parsed_idx is not None:
                committed_idx, diag = smoother.observe(parsed_idx)

            raw_stage = (
                GMIStage(parsed_idx).name if parsed_idx is not None else None
            )
            committed_stage = GMIStage(committed_idx).name

            results.append(
                {
                    "case_id": case_id,
                    "step": int(row["step"]),
                    "theme": theme,
                    "expected_raw_stage": expected_raw,
                    "expected_committed_stage": expected_committed,
                    "allowed_raw_stages": json.dumps(allowed_raw),
                    "allowed_committed_stages": json.dumps(allowed_committed),
                    "pred_raw_stage": raw_stage,
                    "pred_committed_stage": committed_stage,
                    "raw_exact_match": raw_stage == expected_raw,
                    "committed_exact_match": committed_stage == expected_committed,
                    "raw_match": stage_in_allowed(raw_stage, allowed_raw),
                    "committed_match": stage_in_allowed(
                        committed_stage, allowed_committed
                    ),
                    "decision": diag.get("decision"),
                    "pending_stage": diag.get("pending_stage"),
                    "support_count": diag.get("support_count"),
                    "support_threshold": diag.get("support_threshold"),
                    "dwell_turns": diag.get("dwell_turns"),
                    "response": response,
                    "notes": row.get("notes", ""),
                }
            )
    return results


def warmup_llm(llm: LLMRouter) -> None:
    print("[Stage Benchmark] Warming up LLMRouter chat path...")
    response = llm.chat(
        [{"role": "user", "content": "Reply with the single word READY."}],
        temperature=0.0,
        max_tokens=8,
    )
    preview = " ".join(response.split())
    if len(preview) > 120:
        preview = preview[:117] + "..."
    print(f"[Stage Benchmark] Warmup response: {preview!r}")


def summarize(results: List[Dict[str, object]]) -> Dict[str, object]:
    total = len(results)
    raw_correct = sum(1 for r in results if r["raw_match"])
    committed_correct = sum(1 for r in results if r["committed_match"])
    raw_exact_correct = sum(1 for r in results if r["raw_exact_match"])
    committed_exact_correct = sum(1 for r in results if r["committed_exact_match"])
    parse_failures = sum(1 for r in results if r["pred_raw_stage"] is None)

    def bounds(allowed_json: str) -> tuple[int, int]:
        allowed = json.loads(allowed_json)
        values = [GMIStage[str(stage)].value for stage in allowed]
        return min(values), max(values)

    over_advances = sum(
        1
        for r in results
        if r["pred_committed_stage"] is not None
        and GMIStage[str(r["pred_committed_stage"])].value
        > bounds(str(r["allowed_committed_stages"]))[1]
    )
    under_advances = sum(
        1
        for r in results
        if r["pred_committed_stage"] is not None
        and GMIStage[str(r["pred_committed_stage"])].value
        < bounds(str(r["allowed_committed_stages"]))[0]
    )
    return {
        "num_rows": total,
        "raw_accuracy": raw_correct / total if total else 0.0,
        "committed_accuracy": committed_correct / total if total else 0.0,
        "raw_exact_accuracy": raw_exact_correct / total if total else 0.0,
        "committed_exact_accuracy": committed_exact_correct / total if total else 0.0,
        "parse_failures": parse_failures,
        "over_advance_count": over_advances,
        "under_advance_count": under_advances,
    }


def write_outputs(output_dir: pathlib.Path, results: List[Dict[str, object]], summary: Dict[str, object]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "stage_benchmark_results.csv"
    json_path = output_dir / "stage_benchmark_summary.json"

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"[Stage Benchmark] Results -> {csv_path}")
    print(f"[Stage Benchmark] Summary -> {json_path}")


def main() -> None:
    load_dotenv()

    parser = argparse.ArgumentParser(description="Offline semantic benchmark for stage estimation")
    parser.add_argument(
        "--cases",
        type=str,
        required=True,
        help="JSONL file with benchmark cases. Public release does not bundle paper case files.",
    )
    parser.add_argument(
        "--prompt-dir",
        type=str,
        default="data/prompts",
        help="Prompt directory containing gmi_stages/stage_classification_prompt.txt",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory for benchmark artifacts",
    )
    parser.add_argument(
        "--mock-from-gold",
        action="store_true",
        help="Use expected_raw_stage as the model response for local dry-run validation",
    )
    parser.add_argument(
        "--case-id",
        action="append",
        default=[],
        help="Only run a specific benchmark case_id. Can be passed multiple times.",
    )
    parser.add_argument("--llm-provider", type=str, default="vllm")
    parser.add_argument("--llm-model", type=str, default="mistralai/Mistral-Nemo-Instruct-2407")
    parser.add_argument("--llm-base-url", type=str, default=None)
    parser.add_argument("--history-len", type=int, default=5)
    parser.add_argument("--min-support", type=int, default=3)
    parser.add_argument("--jump-min-support", type=int, default=4)
    parser.add_argument("--recent-support", type=int, default=2)
    parser.add_argument("--min-dwell-turns", type=int, default=2)
    parser.add_argument("--max-delta-per-commit", type=int, default=1)
    parser.add_argument("--regress-extra-support", type=int, default=1)
    args = parser.parse_args()

    cases_path = pathlib.Path(args.cases)
    prompt_dir = pathlib.Path(args.prompt_dir)
    if not cases_path.exists():
        raise SystemExit(f"Cases file not found: {cases_path}")

    if args.output_dir:
        output_dir = pathlib.Path(args.output_dir)
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = _PROJECT_ROOT / "eval_results" / f"stage_benchmark_{timestamp}"

    llm = None
    if not args.mock_from_gold:
        if args.llm_provider == "vllm" and not args.llm_base_url:
            raise SystemExit("--llm-base-url is required when using --llm-provider vllm")
        llm = LLMRouter(
            provider=args.llm_provider,
            model=args.llm_model,
            base_url=args.llm_base_url,
        )
        warmup_llm(llm)

    cases = filter_cases(load_cases(cases_path), args.case_id)
    if not cases:
        raise SystemExit("No benchmark cases selected after applying --case-id filters")
    prompt_template = load_stage_prompt(prompt_dir)
    results = evaluate_cases(
        cases,
        llm=llm,
        prompt_template=prompt_template,
        mock_from_gold=args.mock_from_gold,
        smoother_kwargs={
            "history_len": args.history_len,
            "min_support": args.min_support,
            "jump_min_support": args.jump_min_support,
            "recent_support": args.recent_support,
            "min_dwell_turns": args.min_dwell_turns,
            "max_delta_per_commit": args.max_delta_per_commit,
            "regress_extra_support": args.regress_extra_support,
            "initial_stage_idx": GMIStage.ENGAGING.value,
        },
    )
    summary = summarize(results)
    write_outputs(output_dir, results, summary)

    print("\n[Stage Benchmark] Summary")
    for key, value in summary.items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
