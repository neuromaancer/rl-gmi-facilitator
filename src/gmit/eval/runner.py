"""
runner.py — Evaluation pipeline orchestrator.

Loads CSV dialogue data, runs all enabled metrics on ALL turns
(facilitator + participant), aggregates results, and saves outputs.

Supports two sampling modes for LLM-as-Judge:
  - 'episodes': Sample N full episodes (original behaviour)
  - 'turns':    Stratified turn-level sampling — N turns per participant pair,
                ensuring all 6 pair combinations are represented.
"""

from __future__ import annotations

import csv
import json
import os
import random as _random
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


def _load_csv(csv_path: str) -> List[Dict[str, str]]:
    """Load dialogue act CSV into list of row dicts."""
    rows = []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(dict(row))
    return rows


def _group_by_episode(rows: List[Dict[str, str]]) -> Dict[str, List[Dict[str, str]]]:
    """Group rows by episode ID."""
    episodes: Dict[str, List[Dict[str, str]]] = {}
    for row in rows:
        ep = row.get("episode", "0")
        episodes.setdefault(ep, []).append(row)
    return episodes


def _normalize_csv_row(row: Dict[str, str]) -> Dict[str, str]:
    """Normalise a CSV row so both benchmark and training formats are handled.

    Training CSVs have ``epoch``, ``stage_before``, ``stage_after``.
    Benchmark CSVs have ``stage``.
    This helper ensures every row has a ``stage`` key.
    """
    if "stage" not in row:
        row["stage"] = row.get("stage_after", row.get("stage_before", "Unknown"))
    return row


def _pair_key(row: Dict[str, str]) -> str:
    """Return a canonical participant-pair key for a row."""
    pa = row.get("participant_a_type", "UNK")
    pb = row.get("participant_b_type", "UNK")
    return f"{pa}+{pb}"


def _sample_turns_stratified(
    rows: List[Dict[str, str]],
    turns_per_pair: int = 5,
    context_window: int = 10,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Sample turns (all speakers) stratified by participant pair.

    For each unique participant pair, sample *turns_per_pair* turns.
    Each returned turn dict includes its preceding context.
    When *context_window* is 0, all preceding turns are included.

    Returns
    -------
    sampled_turns : list[dict]
        Each dict has: context, response, speaker, act, turn, episode, pair.
    pair_counts : dict[str, int]
        Number of turns actually sampled per pair (may be < turns_per_pair if
        the pair has fewer facilitator turns).
    """
    rng = _random.Random(seed)

    # Normalise rows
    rows = [_normalize_csv_row(r) for r in rows]

    # Group rows by episode, preserving order
    episodes = _group_by_episode(rows)

    # Build (turn_dict, pair_key) for every turn (facilitator + participant)
    turn_pool: Dict[str, List[Dict[str, Any]]] = {}  # pair -> list of turn dicts

    for ep_id, ep_rows in episodes.items():
        context_lines: List[str] = []
        for row in ep_rows:
            speaker = row.get("speaker", "")
            act = row.get("act", "")
            text = row.get("text", "")
            turn_num = row.get("turn", 0)
            pair = _pair_key(row)

            ctx = (
                "\n".join(context_lines[-context_window:])
                if context_window > 0
                else "\n".join(context_lines)
            )

            td = {
                "context": ctx,
                "response": text,
                "speaker": speaker,
                "act": act,
                "turn": turn_num,
                "episode": ep_id,
                "pair": pair,
            }
            turn_pool.setdefault(pair, []).append(td)

            context_lines.append(f"{speaker} ({act}): {text}")

    # Stratified sample
    sampled: List[Dict[str, Any]] = []
    pair_counts: Dict[str, int] = {}
    for pair, pool in sorted(turn_pool.items()):
        n = min(turns_per_pair, len(pool))
        chosen = rng.sample(pool, n)
        sampled.extend(chosen)
        pair_counts[pair] = n

    return sampled, pair_counts


def _extract_turns_with_context(
    da_rows: List[Dict[str, str]],
    context_window: int = 10,
) -> List[Dict[str, Any]]:
    """
    Extract ALL turns with their preceding context.

    Returns list of dicts with: context, speaker, response, act, turn, etc.
    """
    turns: List[Dict[str, Any]] = []
    context_lines: List[str] = []

    for row in da_rows:
        speaker = row.get("speaker", "")
        act = row.get("act", "")
        text = row.get("text", "")
        turn_num = row.get("turn", 0)

        # Build context from preceding turns (0 = unlimited)
        context = (
            "\n".join(context_lines[-context_window:])
            if context_window > 0
            else "\n".join(context_lines)
        )

        turns.append(
            {
                "context": context,
                "response": text,
                "speaker": speaker,
                "act": act,
                "turn": turn_num,
            }
        )

        # Add current turn to context for next iteration
        context_lines.append(f"{speaker} ({act}): {text}")

    return turns


def run_evaluation(
    csv_path: str,
    output_dir: str,
    device: str = "cuda",
    enable_bartscore: bool = True,
    enable_unieval: bool = True,
    enable_llm_judge: bool = False,
    llm_judge_router=None,
    llm_judge_provider: str = "groq",
    max_workers: int = 4,
    bartscore_batch_size: int = 4,
    context_window: int = 10,
    eval_episodes: int = 5,
    sample_mode: str = "episodes",
    turns_per_pair: int = 5,
) -> Dict[str, Any]:
    """
    Run the full evaluation pipeline on ALL turns.

    Saves:
        - eval_results.json: Full results with all metrics
        - eval_scores.csv: Per-turn scores in a flat table
        - eval_judge_details.json: Detailed LLM judge output (if enabled)
    """
    os.makedirs(output_dir, exist_ok=True)

    # ─── Auto-detect CUDA availability ───
    try:
        import torch

        if device == "cuda" and not torch.cuda.is_available():
            print(
                "[Eval] WARNING: --device cuda but no GPU found. Falling back to CPU."
            )
            device = "cpu"
    except ImportError:
        device = "cpu"

    # ─── PyTorch 2.6+ compatibility: allow torch.load for UniEval ───
    # UniEval's model uses pytorch_model.bin which triggers CVE-2025-32434 check
    os.environ.setdefault("TORCH_FORCE_WEIGHTS_ONLY_LOAD", "0")

    print(f"[Eval] Loading CSV: {csv_path}")
    print(f"[Eval] Device: {device}")

    rows = [_normalize_csv_row(r) for r in _load_csv(csv_path)]
    all_episodes = _group_by_episode(rows)
    print(f"[Eval] Loaded {len(rows)} rows across {len(all_episodes)} episodes")

    # ─── Episode sampling ───
    sorted_ep_ids = sorted(all_episodes.keys(), key=int)
    if eval_episodes and 0 < eval_episodes < len(sorted_ep_ids):
        import random

        sampled_ids = sorted(random.sample(sorted_ep_ids, eval_episodes), key=int)
        episodes = {eid: all_episodes[eid] for eid in sampled_ids}
        sampled_rows = [r for eid in sampled_ids for r in all_episodes[eid]]
        print(
            f"[Eval] Sampled {len(episodes)}/{len(all_episodes)} episodes: {sampled_ids}"
        )
        print(
            f"[Eval] Evaluating {len(sampled_rows)} turns (all speakers, all turns in sampled episodes)"
        )
    else:
        episodes = all_episodes
        sampled_rows = rows
        print(f"[Eval] Evaluating all {len(all_episodes)} episodes ({len(rows)} turns)")

    results: Dict[str, Any] = {
        "csv_path": csv_path,
        "n_rows_total": len(rows),
        "n_episodes_total": len(all_episodes),
        "n_episodes_evaluated": len(episodes),
        "episodes_evaluated": sorted(episodes.keys(), key=int),
        "n_turns_evaluated": len(sampled_rows),
        "sample_mode": sample_mode,
        "device": device,
    }

    # Collect ALL turns across sampled episodes
    all_turns: List[Dict[str, Any]] = []
    for ep_id, ep_rows in sorted(episodes.items(), key=lambda x: int(x[0])):
        turns = _extract_turns_with_context(ep_rows, context_window)
        for t in turns:
            t["episode"] = ep_id
        all_turns.extend(turns)

    # Filter out turns with empty text
    all_turns = [t for t in all_turns if t["response"].strip()]
    contexts = [t["context"] for t in all_turns]
    responses = [t["response"] for t in all_turns]

    n_steps = (
        2
        + int(enable_bartscore)
        + int(enable_unieval)
        + int(enable_llm_judge)
    )
    step = 0
    total_start = time.time()
    print(f"[Eval] Pipeline: {n_steps} steps to run on {len(all_turns)} turns")
    sys.stdout.flush()

    # ─── BARTScore ───
    if enable_bartscore:
        step += 1
        print(f"\n[Eval] ━━━ Step {step}/{n_steps}: BARTScore ━━━")
        t0 = time.time()
        try:
            from gmit.eval.metrics import compute_bartscore

            bs_scores = compute_bartscore(
                contexts,
                responses,
                device=device,
                batch_size=bartscore_batch_size,
            )

            # Per-turn scores
            for i, turn in enumerate(all_turns):
                turn["bartscore"] = bs_scores[i]

            # Aggregate
            arr = np.array(bs_scores)
            results["bartscore"] = {
                "mean": round(float(arr.mean()), 4),
                "std": round(float(arr.std()), 4),
                "min": round(float(arr.min()), 4),
                "max": round(float(arr.max()), 4),
            }

            # By speaker
            for speaker in ["Facilitator"]:
                speaker_scores = [
                    t["bartscore"] for t in all_turns if t["speaker"] == speaker
                ]
                if speaker_scores:
                    arr_sp = np.array(speaker_scores)
                    results["bartscore"][f"{speaker.lower()}_mean"] = round(
                        float(arr_sp.mean()), 4
                    )
            participant_scores = [
                t["bartscore"] for t in all_turns if t["speaker"] != "Facilitator"
            ]
            if participant_scores:
                arr_p = np.array(participant_scores)
                results["bartscore"]["participant_mean"] = round(float(arr_p.mean()), 4)

            elapsed = time.time() - t0
            print(
                f"[Eval] ✓ BARTScore done in {elapsed:.1f}s — mean={results['bartscore']['mean']:.4f}"
            )
            sys.stdout.flush()
        except Exception as e:
            print(f"[Eval] ✗ BARTScore FAILED ({time.time() - t0:.1f}s): {e}")
            results["bartscore"] = {"error": str(e)}
            sys.stdout.flush()

    # ─── UniEval ───
    if enable_unieval:
        step += 1
        print(f"\n[Eval] ━━━ Step {step}/{n_steps}: UniEval ━━━")
        t0 = time.time()
        try:
            from gmit.eval.metrics import compute_unieval

            unieval_scores = compute_unieval(contexts, responses, device=device)

            # Per-turn scores
            for dim, scores_list in unieval_scores.items():
                for i, turn in enumerate(all_turns):
                    turn[f"unieval_{dim}"] = scores_list[i]

            # Aggregate
            results["unieval"] = {}
            for dim, scores_list in unieval_scores.items():
                arr = np.array(scores_list)
                results["unieval"][dim] = {
                    "mean": round(float(arr.mean()), 4),
                    "std": round(float(arr.std()), 4),
                }
                print(f"[Eval]   {dim}: {results['unieval'][dim]['mean']:.4f}")
            elapsed = time.time() - t0
            print(f"[Eval] ✓ UniEval done in {elapsed:.1f}s")
            sys.stdout.flush()

        except Exception as e:
            print(f"[Eval] ✗ UniEval FAILED ({time.time() - t0:.1f}s): {e}")
            results["unieval"] = {"error": str(e)}
            sys.stdout.flush()

    # ─── Distinct-n ───
    step += 1
    print(f"\n[Eval] ━━━ Step {step}/{n_steps}: Distinct-n ━━━")
    try:
        from gmit.eval.metrics import compute_distinct_n

        results["distinct"] = {
            "distinct_1": round(compute_distinct_n(responses, n=1), 4),
            "distinct_2": round(compute_distinct_n(responses, n=2), 4),
        }

        # By speaker
        facilitator_texts = [
            t["response"] for t in all_turns if t["speaker"] == "Facilitator"
        ]
        participant_texts = [
            t["response"] for t in all_turns if t["speaker"] != "Facilitator"
        ]

        if facilitator_texts:
            results["distinct"]["facilitator_distinct_1"] = round(
                compute_distinct_n(facilitator_texts, n=1), 4
            )
            results["distinct"]["facilitator_distinct_2"] = round(
                compute_distinct_n(facilitator_texts, n=2), 4
            )
        if participant_texts:
            results["distinct"]["participant_distinct_1"] = round(
                compute_distinct_n(participant_texts, n=1), 4
            )
            results["distinct"]["participant_distinct_2"] = round(
                compute_distinct_n(participant_texts, n=2), 4
            )

        print(
            f"[Eval] Distinct-1={results['distinct']['distinct_1']:.4f}, Distinct-2={results['distinct']['distinct_2']:.4f}"
        )
    except Exception as e:
        print(f"[Eval] Distinct-n FAILED: {e}")
        results["distinct"] = {"error": str(e)}

    # ─── MI-Specific ───
    step += 1
    print(f"\n[Eval] ━━━ Step {step}/{n_steps}: MI-Specific Metrics ━━━")
    try:
        from gmit.eval.metrics import compute_mi_metrics

        results["mi_specific"] = compute_mi_metrics(sampled_rows)
        print(
            f"[Eval] MI metrics computed (total turns: {results['mi_specific']['total_turns']})"
        )
    except Exception as e:
        print(f"[Eval] MI-specific FAILED: {e}")
        results["mi_specific"] = {"error": str(e)}

    # ─── LLM-as-Judge ───
    judge_details = []
    if enable_llm_judge and llm_judge_router is not None:
        step += 1
        print(f"\n[Eval] ━━━ Step {step}/{n_steps}: LLM-as-Judge ━━━")
        t0 = time.time()
        # No rate limiting needed for local vLLM server
        judge_delay = 0.0 if llm_judge_provider == "vllm" else 1.0

        try:
            from gmit.eval.llm_judges import (
                aggregate_judge_scores,
                judge_dialogues,
                judge_episode,
                judge_sampled_turns,
            )

            if sample_mode == "dialogue":
                # ── Dialogue-level: 1 LLM call per episode ──
                print(
                    f"[Eval] Dialogue mode: {len(episodes)} episodes (1 LLM call each)"
                )
                sys.stdout.flush()

                dialogue_results = judge_dialogues(
                    llm=llm_judge_router,
                    episodes=episodes,
                    rate_limit_delay=judge_delay,
                    temperature=0.1,
                    max_workers=max_workers,
                )

                # Convert to standard format for aggregation
                judge_details = dialogue_results
                results["llm_judge"] = aggregate_judge_scores(
                    dialogue_results,
                    by_speaker=False,
                    by_pair=False,
                )
                results["llm_judge"]["mode"] = "dialogue"
                results["llm_judge"]["n_episodes"] = len(episodes)

            elif sample_mode == "turns":
                # ── Stratified turn-level sampling ──
                sampled_judge_turns, pair_counts = _sample_turns_stratified(
                    rows,
                    turns_per_pair=turns_per_pair,
                    context_window=context_window,
                )
                total_judge_turns = len(sampled_judge_turns)
                print(
                    f"[Eval] Turn-sampled mode: {total_judge_turns} turns "
                    f"across {len(pair_counts)} pairs"
                )
                for pair, cnt in sorted(pair_counts.items()):
                    print(f"[Eval]   {pair}: {cnt} turns")
                sys.stdout.flush()

                judge_details = judge_sampled_turns(
                    llm=llm_judge_router,
                    sampled_turns=sampled_judge_turns,
                    rate_limit_delay=judge_delay,
                    max_workers=max_workers,
                )

                results["llm_judge"] = aggregate_judge_scores(
                    judge_details,
                    by_speaker=True,
                    by_pair=True,
                )
                results["llm_judge"]["pair_counts"] = pair_counts

            else:
                # ── Original: judge all turns in sampled episodes ──
                total_judge_turns = sum(len(v) for v in episodes.values())
                judged_so_far = 0
                print(
                    f"[Eval] Judging all {total_judge_turns} turns across "
                    f"{len(episodes)} episodes"
                )

                sorted_eps = sorted(episodes.items(), key=lambda x: int(x[0]))
                for ep_idx, (ep_id, ep_rows) in enumerate(sorted_eps, 1):
                    print(
                        f"[Eval] Episode {ep_id} ({ep_idx}/{len(sorted_eps)}, "
                        f"{len(ep_rows)} turns)..."
                    )
                    sys.stdout.flush()
                    ep_results = judge_episode(
                        llm=llm_judge_router,
                        da_rows=ep_rows,
                        context_window=context_window,
                        rate_limit_delay=judge_delay,
                        max_workers=max_workers,
                    )
                    for r in ep_results:
                        r["episode"] = ep_id
                    judge_details.extend(ep_results)
                    judged_so_far += len(ep_rows)
                    elapsed = time.time() - t0
                    rate = judged_so_far / elapsed if elapsed > 0 else 0
                    eta = (total_judge_turns - judged_so_far) / rate if rate > 0 else 0
                    print(
                        f"[Eval]   → {judged_so_far}/{total_judge_turns} turns judged "
                        f"({elapsed:.0f}s elapsed, ~{eta:.0f}s remaining)"
                    )
                    sys.stdout.flush()

                results["llm_judge"] = aggregate_judge_scores(
                    judge_details,
                    by_speaker=True,
                )

            elapsed = time.time() - t0
            print(f"[Eval] ✓ LLM Judge done in {elapsed:.0f}s — overall scores:")
            for c, v in results["llm_judge"]["overall"].items():
                ci = ""
                if "ci_lower" in v:
                    ci = f" [{v['ci_lower']:.2f}, {v['ci_upper']:.2f}]"
                print(f"  {c}: {v['mean']:.2f} ± {v['std']:.2f}{ci}")
            sys.stdout.flush()

        except Exception as e:
            import traceback

            print(f"[Eval] ✗ LLM Judge FAILED ({time.time() - t0:.0f}s): {e}")
            traceback.print_exc()
            results["llm_judge"] = {"error": str(e)}
            sys.stdout.flush()

    # ─── Save results ───
    total_elapsed = time.time() - total_start
    print(f"\n[Eval] ━━━ All steps complete in {total_elapsed:.0f}s ━━━")
    results_path = os.path.join(output_dir, "eval_results.json")
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"[Eval] Results saved to {results_path}")

    # Per-turn CSV (including judge scores if available)
    csv_out_path = os.path.join(output_dir, "eval_scores.csv")
    _save_per_turn_csv(all_turns, csv_out_path, judge_details=judge_details)
    print(f"[Eval] Per-turn scores saved to {csv_out_path}")

    # Judge details
    if judge_details:
        judge_path = os.path.join(output_dir, "eval_judge_details.json")
        with open(judge_path, "w") as f:
            json.dump(judge_details, f, indent=2, default=str)
        print(f"[Eval] Judge details saved to {judge_path}")

    return results


def _save_per_turn_csv(
    turns: List[Dict[str, Any]],
    path: str,
    judge_details: Optional[List[Dict[str, Any]]] = None,
):
    """Save per-turn evaluation scores to CSV, including judge scores."""
    if not turns:
        return

    # Build judge lookup: (episode, turn, speaker) → scores
    judge_lookup: Dict[tuple, Dict[str, int]] = {}
    if judge_details:
        for jd in judge_details:
            if jd is None:
                continue
            key = (
                str(jd.get("episode", "")),
                str(jd.get("turn", "")),
                str(jd.get("speaker", "")),
            )
            scores = jd.get("scores", {})
            for criterion, score_data in scores.items():
                score = (
                    score_data.get("score", 0) if isinstance(score_data, dict) else 0
                )
                if score > 0:
                    judge_lookup.setdefault(key, {})[f"judge_{criterion}"] = score

    # Collect all score columns
    score_columns = set()
    for t in turns:
        for k in t:
            if k.startswith("bartscore") or k.startswith("unieval_"):
                score_columns.add(k)

    # Add judge columns if we have any
    judge_columns = set()
    for jscores in judge_lookup.values():
        judge_columns.update(jscores.keys())

    all_score_cols = sorted(score_columns) + sorted(judge_columns)
    columns = ["episode", "turn", "speaker", "act", "response"] + all_score_cols

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for t in turns:
            ep = str(t.get("episode", ""))
            turn = str(t.get("turn", ""))
            speaker = str(t.get("speaker", ""))
            row = {
                "episode": ep,
                "turn": turn,
                "speaker": speaker,
                "act": t.get("act", ""),
                "response": t.get("response", ""),
            }
            for col in score_columns:
                row[col] = (
                    round(t.get(col, 0.0), 4)
                    if isinstance(t.get(col), float)
                    else t.get(col, "")
                )
            # Merge judge scores
            key = (ep, turn, speaker)
            if key in judge_lookup:
                row.update(judge_lookup[key])
            writer.writerow(row)
