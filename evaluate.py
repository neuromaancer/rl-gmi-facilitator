#!/usr/bin/env python3
"""
evaluate.py — Auto evaluation of generated GMI chat CSVs.

Metrics:
    - BARTScore (reference-free, enabled by default)
    - UniEval (multi-dimensional dialogue quality, enabled by default)
    - Distinct-1/2 (lexical diversity, always on)
    - MI-Specific (rule-based, always on)
    - LLM-as-Judge (opt-in via --llm-judge)

Usage:
    # Automatic metrics only (no LLM needed):
    python evaluate.py --input data/generated_chats/example_dialogues.csv --device cuda

    # With LLM-as-judge via Groq (set GROQ_API_KEY):
    python evaluate.py --input data/generated_chats/example_dialogues.csv --llm-judge

    # With LLM-as-judge via self-hosted vLLM:
    python evaluate.py --input data/generated_chats/example_dialogues.csv \
        --llm-judge --llm-provider vllm \
        --llm-model "Qwen/Qwen2.5-72B-Instruct-AWQ" \
        --llm-base-url "http://127.0.0.1:8000/v1"
"""

from __future__ import annotations

import argparse
import pathlib
import sys

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "src"))

from dotenv import load_dotenv


def main():
    load_dotenv()

    parser = argparse.ArgumentParser(
        description="Auto evaluation of generated GMI chat CSVs",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    # --- Input / Output ---
    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Path to generated chat CSV file",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Directory to save results (default: same directory as input)",
    )

    # --- Device ---
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device for model-based metrics (cuda/cpu)",
    )

    # --- BARTScore ---
    parser.add_argument(
        "--no-bartscore",
        action="store_true",
        help="Disable BARTScore evaluation",
    )
    parser.add_argument(
        "--bartscore-batch-size",
        type=int,
        default=32,
        help="Batch size for BARTScore inference",
    )

    # --- UniEval ---
    parser.add_argument(
        "--no-unieval",
        action="store_true",
        help="Disable UniEval evaluation",
    )

    # --- LLM-as-Judge ---
    parser.add_argument(
        "--llm-judge",
        action="store_true",
        help="Enable LLM-as-judge evaluation",
    )
    parser.add_argument(
        "--llm-provider",
        type=str,
        default="groq",
        help="LLM provider for judge (groq/vllm/mistral/ollama)",
    )
    parser.add_argument(
        "--llm-model",
        type=str,
        default="qwen/qwen3-32b",
        help="LLM model for judge (default: Qwen3-32B on Groq)",
    )
    parser.add_argument(
        "--llm-base-url",
        type=str,
        default=None,
        help="LLM base URL for judge (required for vllm)",
    )

    # --- Context ---
    parser.add_argument(
        "--context-window",
        type=int,
        default=10,
        help="Number of preceding turns to use as context",
    )
    parser.add_argument(
        "--eval-episodes",
        type=int,
        default=5,
        help="Number of episodes to evaluate (0=all). Default 5 limits model "
        "inference time and optional API usage. All turns in selected episodes are evaluated "
        "across ALL metrics (BARTScore, UniEval, Distinct-n, MI, LLM judge).",
    )
    parser.add_argument(
        "--sample-mode",
        type=str,
        choices=["episodes", "turns", "dialogue"],
        default="episodes",
        help="Sampling strategy for LLM judge: 'episodes' (all turns in sampled episodes), "
        "'turns' (stratified by participant pair), or 'dialogue' (1 call per episode).",
    )
    parser.add_argument(
        "--turns-per-pair",
        type=int,
        default=15,
        help="When --sample-mode=turns, number of turns to sample "
        "per participant pair (default: 15, yields 90 total for 6 pairs).",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=4,
        help="Max parallel workers for LLM judge calls (default: 4).",
    )

    args = parser.parse_args()

    # --- Validate input ---
    input_path = pathlib.Path(args.input)
    if not input_path.exists():
        print(f"ERROR: Input file not found: {args.input}")
        sys.exit(1)

    # --- Determine output directory ---
    if args.output_dir:
        output_dir = args.output_dir
    else:
        output_dir = str(input_path.parent / "eval_output")

    # --- Build LLM router for judge ---
    llm_judge = None
    if args.llm_judge:
        from gmit.utils.llm_router import LLMRouter

        if args.llm_provider == "vllm" and not args.llm_base_url:
            print(
                "ERROR: --llm-base-url is required when using vllm provider for judge"
            )
            sys.exit(1)

        llm_judge = LLMRouter(
            provider=args.llm_provider,
            model=args.llm_model,
            base_url=args.llm_base_url,
        )
        print(f"[Eval] LLM Judge: {args.llm_model} via {args.llm_provider}")

    # --- Run evaluation ---
    from gmit.eval.runner import run_evaluation

    results = run_evaluation(
        csv_path=str(input_path),
        output_dir=output_dir,
        device=args.device,
        enable_bartscore=not args.no_bartscore,
        enable_unieval=not args.no_unieval,
        enable_llm_judge=args.llm_judge,
        llm_judge_router=llm_judge,
        llm_judge_provider=args.llm_provider,
        max_workers=args.max_workers,
        bartscore_batch_size=args.bartscore_batch_size,
        context_window=args.context_window,
        eval_episodes=args.eval_episodes,
        sample_mode=args.sample_mode,
        turns_per_pair=args.turns_per_pair,
    )

    # --- Print summary ---
    print("\n" + "=" * 60)
    print("EVALUATION SUMMARY (all turns)")
    print("=" * 60)

    if "bartscore" in results and "error" not in results["bartscore"]:
        bs = results["bartscore"]
        print(f"  BARTScore (overall): mean={bs['mean']:.4f} ± {bs['std']:.4f}")
        if "facilitator_mean" in bs:
            print(f"    Facilitator:  {bs['facilitator_mean']:.4f}")
        if "participant_mean" in bs:
            print(f"    Participants: {bs['participant_mean']:.4f}")

    if "unieval" in results and "error" not in results["unieval"]:
        print("  UniEval:")
        for dim, vals in results["unieval"].items():
            print(f"    {dim:18s}: {vals['mean']:.4f} ± {vals['std']:.4f}")

    if "distinct" in results and "error" not in results["distinct"]:
        d = results["distinct"]
        print(f"  Distinct-1 (overall):   {d['distinct_1']:.4f}")
        print(f"  Distinct-2 (overall):   {d['distinct_2']:.4f}")
        if "facilitator_distinct_1" in d:
            print(
                f"    Facilitator D-1/D-2:  {d['facilitator_distinct_1']:.4f} / {d['facilitator_distinct_2']:.4f}"
            )
        if "participant_distinct_1" in d:
            print(
                f"    Participant D-1/D-2:    {d['participant_distinct_1']:.4f} / {d['participant_distinct_2']:.4f}"
            )

    if "mi_specific" in results and "error" not in results["mi_specific"]:
        mi = results["mi_specific"]
        print("  MI Metrics:")
        print(f"    Refl/Quest ratio:  {mi['reflection_to_question_ratio']:.2f}")
        print(f"    CT/ST ratio:       {mi['ct_st_ratio']:.2f}")
        print(f"    Act entropy:       {mi['facilitator_act_entropy']:.2f}")
        print(f"    Stage:             {mi['final_stage']}")
        print(f"    Total turns:       {mi['total_turns']}")

    if "llm_judge" in results and "error" not in results.get("llm_judge", {}):
        print("  LLM Judge (overall):")
        for criterion, vals in results["llm_judge"].get("overall", {}).items():
            print(f"    {criterion:18s}: {vals['mean']:.2f} ± {vals['std']:.2f}")
        if "by_speaker" in results["llm_judge"]:
            for speaker, criteria in results["llm_judge"]["by_speaker"].items():
                print(f"  LLM Judge ({speaker}):")
                for criterion, vals in criteria.items():
                    print(f"    {criterion:18s}: {vals['mean']:.2f}")
        if "by_pair" in results["llm_judge"]:
            for pair, criteria in results["llm_judge"]["by_pair"].items():
                print(f"  LLM Judge ({pair}):")
                for criterion, vals in criteria.items():
                    print(
                        f"    {criterion:18s}: {vals['mean']:.2f} ± {vals['std']:.2f}"
                    )

    print(f"\n  Results saved to: {output_dir}/")
    print("=" * 60)


if __name__ == "__main__":
    main()
