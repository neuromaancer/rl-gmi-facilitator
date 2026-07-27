"""
metrics.py — Automatic evaluation metrics for generated GMI dialogues.

Uses original codebases:
    - BARTScore from lib/BARTScore (neulab/BARTScore)
    - UniEval from lib/UniEval (maszhongming/UniEval)

All turns (facilitator + participant) are evaluated for overall dialogue quality.
"""

from __future__ import annotations

import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    import numpy as np
except ImportError:
    np = None  # Lazy: will fail at function call time if not installed

from gmit.agents.taxonomy import ParticipantAct, normalize_participant_category

# ─── Add lib repos to sys.path ───
_LIB_DIR = Path(__file__).resolve().parents[3] / "lib"
_BARTSCORE_DIR = str(_LIB_DIR / "BARTScore")
_UNIEVAL_DIR = str(_LIB_DIR / "UniEval")

if _BARTSCORE_DIR not in sys.path:
    sys.path.insert(0, _BARTSCORE_DIR)
if _UNIEVAL_DIR not in sys.path:
    sys.path.insert(0, _UNIEVAL_DIR)


_BASELINE_FACILITATOR_ACT_MAP = {
    "Greeting or Closing": "GREET_CLOSE",
    "Backchannel": "BACKCHANNEL",
    "Progress Acknowledgment and Encouragement": "ACK_ENCOURAGE",
    "Planning with the Participant": "PLAN_WITH_PARTICIPANT",
    "Ask for Information": "ASK_INFO",
    "Empathic Reaction": "EMPATHIC_REACT",
    "Experience Normalization and Reassurance": "NORMALIZE_REASSURE",
    "Reflection": "REFLECTION",
    "Ask about current Emotions": "ASK_EMOTION",
    "Give Solution": "GIVE_SOLUTION",
    "Medical Education and Guidance": "EDUCATE_GUIDE",
    "ask for consent or validation": "ASK_CONSENT",
    "Invite to Shift Outlook": "INVITE_SHIFT",
    "No Act": "NO_ACT",
}


def _canonicalize_facilitator_act(act: Any) -> str:
    raw = str(act or "").strip()
    return _BASELINE_FACILITATOR_ACT_MAP.get(raw, raw.upper())


def _is_reflection_act(act: Any) -> bool:
    canonical = _canonicalize_facilitator_act(act)
    return canonical == "REFLECTION"


def _is_question_act(act: Any) -> bool:
    canonical = _canonicalize_facilitator_act(act)
    return canonical.startswith("ASK_") or "QUESTION" in canonical or "PROBE" in canonical


def _normalize_participant_act(act: Any) -> ParticipantAct:
    return normalize_participant_category(str(act or ""))


# ─────────────────────────────────────────────────────────
#  BARTScore  (from lib/BARTScore)
# ─────────────────────────────────────────────────────────


def compute_bartscore(
    contexts: List[str],
    responses: List[str],
    device: str = "cuda",
    batch_size: int = 4,
    model_checkpoint: str = "facebook/bart-large-cnn",
) -> List[float]:
    """
    Compute BARTScore: log P(response | context). Higher = better.

    Evaluates ALL turns (facilitator + participant) — each response scored
    given its preceding conversation context.

    Uses the original neulab/BARTScore implementation.
    """
    from bart_score import BARTScorer

    assert len(contexts) == len(responses)
    scorer = BARTScorer(device=device, checkpoint=model_checkpoint)
    return scorer.score(contexts, responses, batch_size=batch_size)


# ─────────────────────────────────────────────────────────
#  UniEval  (from lib/UniEval)
# ─────────────────────────────────────────────────────────

UNIEVAL_DIMENSIONS = [
    "naturalness",
    "coherence",
    "engagingness",
    "groundedness",
    "understandability",
]


def compute_unieval(
    contexts: List[str],
    responses: List[str],
    device: str = "cuda",
    dimensions: Optional[List[str]] = None,
) -> Dict[str, List[float]]:
    """
    Compute UniEval dialogue quality scores across multiple dimensions.

    Uses the original maszhongming/UniEval implementation with the
    MingZhong/unieval-dialog model.

    Evaluates ALL turns (facilitator + participant) for overall dialogue quality.

    Args:
        contexts: Dialogue history strings (use \\n to separate turns, end with \\n\\n).
        responses: Response strings to evaluate.
        dimensions: Which dimensions. Defaults to all 5.

    Returns:
        Dict: dimension → list of float scores.
    """
    # ─── PyTorch 2.6+ compatibility ───
    # UniEval loads pytorch_model.bin via torch.load, which PyTorch 2.6+
    # blocks by default (CVE-2025-32434). We monkey-patch torch.load to
    # allow weights_only=False without touching the original UniEval repo.
    import functools

    import torch

    _original_torch_load = torch.load

    @functools.wraps(_original_torch_load)
    def _patched_torch_load(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return _original_torch_load(*args, **kwargs)

    torch.load = _patched_torch_load

    try:
        from metric.evaluator import get_evaluator
        from utils import convert_to_json

        assert len(contexts) == len(responses)

        if dimensions is None:
            dimensions = list(UNIEVAL_DIMENSIONS)

        # UniEval expects specific input format for dialogue:
        # src_list = dialogue histories, context_list = factual context
        # For our case, the context IS the dialogue history
        data = convert_to_json(
            output_list=responses,
            src_list=contexts,
            context_list=contexts,  # Use dialogue history as context for groundedness/engagingness
        )

        evaluator = get_evaluator("dialogue", device=device)
        eval_scores = evaluator.evaluate(data, dims=dimensions, overall=False)

        # eval_scores is a list of dicts, one per sample
        result: Dict[str, List[float]] = {dim: [] for dim in dimensions}
        for sample_scores in eval_scores:
            for dim in dimensions:
                result[dim].append(float(sample_scores.get(dim, 0.0)))

        return result
    finally:
        # Restore original torch.load
        torch.load = _original_torch_load


# ─────────────────────────────────────────────────────────
#  Distinct-n  (pure Python, no external deps)
# ─────────────────────────────────────────────────────────


def _get_ngrams(tokens: List[str], n: int) -> List[Tuple[str, ...]]:
    """Extract n-grams from a list of tokens."""
    return [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]


def compute_distinct_n(responses: List[str], n: int = 1) -> float:
    """
    Compute Distinct-n: ratio of unique n-grams to total n-grams.

    Computed across ALL turns for overall dialogue diversity.
    Higher = more lexically diverse. Range: 0 to 1.
    """
    all_ngrams: List[Tuple[str, ...]] = []
    for resp in responses:
        tokens = resp.lower().split()
        all_ngrams.extend(_get_ngrams(tokens, n))

    if not all_ngrams:
        return 0.0
    return len(set(all_ngrams)) / len(all_ngrams)


def compute_distinct_n_per_response(responses: List[str], n: int = 1) -> List[float]:
    """Compute Distinct-n per individual response."""
    scores = []
    for resp in responses:
        tokens = resp.lower().split()
        ngrams = _get_ngrams(tokens, n)
        scores.append(len(set(ngrams)) / len(ngrams) if ngrams else 0.0)
    return scores


# ─────────────────────────────────────────────────────────
#  MI-Specific Metrics  (rule-based, from dialogue act data)
# ─────────────────────────────────────────────────────────


def compute_mi_metrics(da_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Compute MI-specific evaluation metrics from dialogue act rows.

    Uses both facilitator and participant data for overall session quality.
    """
    facilitator_rows = [r for r in da_rows if r.get("speaker") == "Facilitator"]
    participant_rows = [r for r in da_rows if r.get("speaker") != "Facilitator"]

    # --- Facilitator act distribution ---
    t_acts = [_canonicalize_facilitator_act(r.get("act", "")) for r in facilitator_rows]
    t_act_counts: Counter = Counter(t_acts)
    n_reflections = sum(v for k, v in t_act_counts.items() if _is_reflection_act(k))
    n_questions = sum(v for k, v in t_act_counts.items() if _is_question_act(k))
    reflection_to_question = (n_reflections + 1) / (n_questions + 1)
    n_facilitator = max(len(facilitator_rows), 1)
    reflection_rate = n_reflections / n_facilitator
    question_rate = n_questions / n_facilitator

    # --- Participant act analysis ---
    p_acts = [_normalize_participant_act(r.get("act", "")) for r in participant_rows]
    n_participants = max(len(p_acts), 1)

    n_change = sum(1 for a in p_acts if a == ParticipantAct.CHANGE_FUTURE)
    n_sustain = sum(1 for a in p_acts if a == ParticipantAct.SUSTAIN_FUTURE)

    ct_ratio = n_change / n_participants
    st_ratio = n_sustain / n_participants
    ct_st_ratio = (n_change + 1) / (n_sustain + 1)

    # --- Stage progression ---
    stages_order = [
        "ENGAGING",
        "EXPLORING",
        "BROADENING",
        "MOVING_TO_ACTION",
        "TERMINATION",
    ]
    final_stages = [
        (r.get("stage_after") or r.get("stage", "ENGAGING")).upper()
        for r in da_rows
        if r.get("stage_after") or r.get("stage")
    ]
    final_stage = final_stages[-1] if final_stages else "ENGAGING"

    stage_score = 0.0
    for i, s in enumerate(stages_order):
        if s in final_stage:
            stage_score = i / max(len(stages_order) - 1, 1)
            break

    # --- Facilitator act entropy ---
    total_t = max(sum(t_act_counts.values()), 1)
    entropy = -sum(
        (c / total_t) * math.log2(c / total_t) for c in t_act_counts.values() if c > 0
    )

    # --- Response length stats (all speakers) ---
    all_lengths = [len(r.get("text", "").split()) for r in da_rows]
    t_lengths = [len(r.get("text", "").split()) for r in facilitator_rows]
    p_lengths = [len(r.get("text", "").split()) for r in participant_rows]

    return {
        "reflection_to_question_ratio": round(reflection_to_question, 3),
        "n_reflections": n_reflections,
        "n_questions": n_questions,
        "reflection_rate": round(reflection_rate, 3),
        "question_rate": round(question_rate, 3),
        "change_talk_ratio": round(ct_ratio, 3),
        "sustain_talk_ratio": round(st_ratio, 3),
        "ct_st_ratio": round(ct_st_ratio, 3),
        "stage_progression_score": round(stage_score, 3),
        "final_stage": final_stage,
        "facilitator_act_entropy": round(entropy, 3),
        "facilitator_act_diversity": len(set(t_acts)),
        "facilitator_act_distribution": dict(t_act_counts),
        "avg_facilitator_response_length": round(float(np.mean(t_lengths)), 1)
        if t_lengths
        else 0.0,
        "avg_participant_response_length": round(float(np.mean(p_lengths)), 1)
        if p_lengths
        else 0.0,
        "avg_overall_response_length": round(float(np.mean(all_lengths)), 1)
        if all_lengths
        else 0.0,
        "total_turns": len(da_rows),
        "total_facilitator_turns": len(facilitator_rows),
        "total_participant_turns": len(participant_rows),
    }
