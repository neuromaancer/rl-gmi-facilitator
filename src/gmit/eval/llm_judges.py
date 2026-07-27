"""
llm_judges.py — Two-tier LLM-as-judge evaluation for GMI dialogue quality.

Prompt design grounded in:
  - Zheng et al. (2023, NeurIPS) — MT-Bench: positivity bias, detailed anchoring
  - Liu et al. (2023, EMNLP) — G-Eval: chain-of-thought before scoring
  - Basar et al. (2025, COLING) — Original 4 criteria

Two-tier strategy (balances speed vs depth):
  - TURN-LEVEL:  v2 anchored scoring, NO chain-of-thought (fast, flat JSON)
  - DIALOGUE-LEVEL: Full CoT critique-first + 5th criterion (strategic_variety)

Rate limiting: max 30 requests/minute with configurable delay.
"""

from __future__ import annotations

import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List

# ─────────────────────────────────────────────────────────
#  Turn-level criteria (4 criteria, anchored 1/3/5)
# ─────────────────────────────────────────────────────────

CRITERIA_DESCRIPTIONS = {
    "appropriateness": (
        "whether the response is emotionally, ethically, and contextually "
        "appropriate for a Group Motivational Interviewing session."
    ),
    "specificity": (
        "whether the response contains concrete elements from the participant's "
        "own words, experiences, or emotions — rather than generic filler."
    ),
    "engagement": (
        "whether the response creates space for continued conversation "
        "and invites the participant (or the group) to go deeper."
    ),
    "naturalness": (
        "whether the response sounds like natural spoken language from a "
        "real facilitator — not robotic, repetitive, or formulaic."
    ),
}

# Detailed score anchors per criterion (used in turn-level prompt)
_SCORE_ANCHORS = {
    "appropriateness": {
        1: (
            "Clearly inappropriate: lectures, moralizes, argues, gives unsolicited "
            "advice, dismisses participant feelings, or uses MI-inconsistent techniques "
            "(e.g., confrontation, directing, labeling)."
        ),
        3: (
            "Generally safe and non-harmful, but generic — could appear in any "
            "GMI context without being specifically tailored to MI or to what "
            "the participant just said."
        ),
        5: (
            "Precisely attuned to the participant's emotional state and group dynamic. "
            "Applies MI-consistent technique (reflection, open question, affirmation) "
            "that fits the specific moment and advances the facilitative goal."
        ),
    },
    "specificity": {
        1: (
            "Completely generic, could be said to any participant in any session. "
            "E.g., 'That sounds really important to you.' with no reference to "
            "what the participant actually said."
        ),
        3: (
            "References the general topic but misses specific words, emotions, or "
            "details. E.g., 'It sounds like diet is something you think about.' "
            "when the participant shared a specific struggle with late-night eating."
        ),
        5: (
            "Directly echoes or builds on the participant's specific words, feelings, "
            "or situation. E.g., after 'I always grab chips when I'm stressed "
            "after work,' the facilitator says 'That after-work stress is a real "
            "trigger for you — the chips become a kind of relief valve.'"
        ),
    },
    "engagement": {
        1: (
            "A dead end: flat acknowledgment, closed statement, or monologue "
            "that leaves no natural opening. E.g., 'Okay. That's good.'"
        ),
        3: (
            "Keeps the conversation going but in a predictable, formulaic way. "
            "E.g., 'Tell me more about that.' — functional but not genuinely "
            "curious or targeted."
        ),
        5: (
            "Opens a specific, inviting thread the participant would naturally want "
            "to follow. May connect to values, leverage group dynamics, or pose "
            "a thought-provoking question."
        ),
    },
    "naturalness": {
        1: (
            "Clearly machine-generated: stilted phrasing, unnatural sentence "
            "structure, or robotic repetition. E.g., 'I hear that you are saying "
            "that you feel stressed. Stress is something that many people experience.'"
        ),
        3: (
            "Grammatically correct and not obviously robotic, but follows a "
            "predictable template that a trained ear would recognize as formulaic."
        ),
        5: (
            "Genuinely conversational — the kind of thing a skilled facilitator "
            "would actually say. Natural rhythm, appropriate brevity, may include "
            "conversational markers (hesitations, qualifiers)."
        ),
    },
}


def _build_criteria_block() -> str:
    """Build the criteria section with score anchors for turn-level prompt."""
    lines = []
    for i, (name, desc) in enumerate(CRITERIA_DESCRIPTIONS.items(), 1):
        anchors = _SCORE_ANCHORS[name]
        lines.append(f"### {i}. {name.replace('_', ' ').title()}")
        lines.append(f"**What to evaluate:** {desc}")
        lines.append("| Score | Description |")
        lines.append("|-------|-------------|")
        lines.append(f"| **1** | {anchors[1]} |")
        lines.append("| **2** | Between 1 and 3. |")
        lines.append(f"| **3** | {anchors[3]} |")
        lines.append("| **4** | Between 3 and 5. |")
        lines.append(f"| **5** | {anchors[5]} |")
        lines.append("")
    return "\n".join(lines)


_JUDGE_SYSTEM_PROMPT = f"""You are a strict evaluator of Group Motivational Interviewing (MI) GMI dialogues.

Your task is to evaluate a single response in a group motivational interviewing session with one facilitator and two participants.
You are an MI expert who notices both good practice AND flaws. You are NOT generous by default.

## IMPORTANT: Use the Full 1-5 Scale
Most responses should NOT score 4 or 5. A score of 3 means "adequate" — this is the expected
baseline for competent but unremarkable responses. Reserve 4-5 for genuinely skilled work.
Reserve 1-2 for clear failures. If everything seems "fine," the score is likely 3.

## Criteria

{_build_criteria_block()}

## Response Format
You MUST reply with ONLY a JSON object (no other text):
{{
  "appropriateness": {{"score": <1-5>, "rationale": "<brief justification>"}},
  "specificity": {{"score": <1-5>, "rationale": "<brief justification>"}},
  "engagement": {{"score": <1-5>, "rationale": "<brief justification>"}},
  "naturalness": {{"score": <1-5>, "rationale": "<brief justification>"}}
}}"""


def _build_judge_prompt(
    context: str,
    speaker: str,
    response: str,
) -> List[Dict[str, str]]:
    """Build messages for evaluating a single turn (all 4 criteria in one call)."""
    user_content = (
        f"## Speaker\n{speaker}\n\n"
        f"## Conversation Context (preceding turns)\n{context}\n\n"
        f"## Response to Evaluate\n{response}\n\n"
        f"Rate this {speaker.lower()}'s response on ALL four criteria. Reply with JSON only."
    )
    return [
        {"role": "system", "content": _JUDGE_SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


def _parse_batched_judge_response(
    raw: str,
    criteria: List[str] | None = None,
) -> Dict[str, Dict[str, Any]]:
    """
    Parse the LLM judge's JSON response into criterion → {score, rationale}.

    Handles two formats:
      - Flat JSON (turn-level): {"appropriateness": {"score": 4, ...}, ...}
      - Nested JSON (dialogue-level CoT): {"critique": {...}, "scores": {"appropriateness": ...}}

    Returns partial results if some criteria fail to parse.
    Also returns "critique" key if present in the response.
    """
    if criteria is None:
        criteria = list(CRITERIA_DESCRIPTIONS.keys())

    raw = raw.strip()

    # Strip markdown code fences if present
    if raw.startswith("```"):
        raw = raw.split("\n", 1)[-1].rsplit("```", 1)[0].strip()

    # For CoT responses, extract the JSON block from the end of the text
    # (the model may output free-text critique before the JSON)
    json_str = raw
    json_match = re.search(r'\{[^{}]*"scores"\s*:\s*\{.*\}\s*\}', raw, re.DOTALL)
    if json_match:
        json_str = json_match.group(0)
    else:
        # Try to find any top-level JSON object
        json_match = re.search(r'\{.*\}', raw, re.DOTALL)
        if json_match:
            json_str = json_match.group(0)

    results: Dict[str, Dict[str, Any]] = {}

    try:
        obj = json.loads(json_str)

        # Handle nested format: {"critique": {...}, "scores": {...}}
        scores_obj = obj.get("scores", obj)

        # Preserve critique if present
        if "critique" in obj:
            results["_critique"] = obj["critique"]

        for criterion in criteria:
            if criterion in scores_obj:
                entry = scores_obj[criterion]
                score = int(entry.get("score", 0))
                rationale = str(entry.get("rationale", ""))
                if 1 <= score <= 5:
                    results[criterion] = {"score": score, "rationale": rationale}
                else:
                    results[criterion] = {
                        "score": 0,
                        "rationale": f"Score {score} out of range",
                    }
        return results
    except (json.JSONDecodeError, ValueError, TypeError, AttributeError):
        pass

    # Fallback: try to extract individual scores via regex
    for criterion in criteria:
        # Anchor tightly: "criterion" ... "score" : <number>
        pattern = rf'"{criterion}".*?"score"\s*:\s*(\d+)'
        match = re.search(pattern, raw, re.DOTALL)
        if match:
            score = int(match.group(1))
            if 1 <= score <= 5:
                results[criterion] = {
                    "score": score,
                    "rationale": "Parsed via fallback",
                }
            else:
                results[criterion] = {
                    "score": 0,
                    "rationale": f"Fallback score {score} out of range [1-5]",
                }

    if not results:
        for criterion in criteria:
            results[criterion] = {
                "score": 0,
                "rationale": f"Failed to parse: {raw[:80]}",
            }

    return results


def judge_turn(
    llm,
    context: str,
    speaker: str,
    response: str,
    temperature: float = 0.1,
    max_retries: int = 3,
) -> Dict[str, Dict[str, Any]]:
    """
    Evaluate a single turn across all 4 criteria in ONE LLM call.

    Returns dict: criterion → {"score": int, "rationale": str}.
    """
    msgs = _build_judge_prompt(context, speaker, response)

    for attempt in range(max_retries):
        try:
            raw = llm.chat(msgs, temperature=temperature, repetition_penalty=1.0)
            results = _parse_batched_judge_response(raw)
            # Check we got valid scores for all criteria
            valid = sum(1 for v in results.values() if v.get("score", 0) > 0)
            if valid >= 3:  # Accept if at least 3/4 parsed
                return results
        except Exception as e:
            if attempt == max_retries - 1:
                return {
                    c: {"score": 0, "rationale": f"LLM error: {e}"}
                    for c in CRITERIA_DESCRIPTIONS
                }

    return {
        c: {"score": 0, "rationale": "All retries failed"}
        for c in CRITERIA_DESCRIPTIONS
    }


def judge_episode(
    llm,
    da_rows: List[Dict[str, Any]],
    context_window: int = 10,
    rate_limit_delay: float = 1.0,
    max_workers: int = 4,
) -> List[Dict[str, Any]]:
    """
    Evaluate ALL turns in an episode (facilitator + participant).

    One LLM call per turn (all 4 criteria batched).
    Uses ThreadPoolExecutor for parallel evaluation with local vLLM.

    Returns list of dicts with per-turn scores.
    """
    n_turns = len(da_rows)

    # Pre-build all turn data with context
    turn_data: List[Dict[str, Any]] = []
    context_lines: List[str] = []
    for row in da_rows:
        speaker = row.get("speaker", "")
        act = row.get("act", "")
        text = row.get("text", "")
        turn_num = row.get("turn", 0)
        ctx = (
            "\n".join(context_lines[-context_window:])
            if context_window > 0
            else "\n".join(context_lines)
        )
        turn_data.append(
            {
                "index": len(turn_data),
                "turn": turn_num,
                "speaker": speaker,
                "act": act,
                "text": text,
                "context": ctx,
            }
        )
        context_lines.append(f"{speaker} ({act}): {text}")

    # Parallel evaluation
    results: List[Dict[str, Any]] = [None] * n_turns  # type: ignore
    counter = {"done": 0}
    lock = threading.Lock()

    def _eval_turn(td: Dict[str, Any]) -> None:
        idx = td["index"]
        if rate_limit_delay > 0:
            time.sleep(rate_limit_delay)
        scores = judge_turn(
            llm=llm,
            context=td["context"],
            speaker=td["speaker"],
            response=td["text"],
        )
        results[idx] = {
            "turn": td["turn"],
            "speaker": td["speaker"],
            "act": td["act"],
            "text": td["text"],
            "scores": scores,
        }
        with lock:
            counter["done"] += 1
            done = counter["done"]
            if done % 10 == 0 or done == n_turns:
                print(f"    {done}/{n_turns} turns judged...", flush=True)

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(_eval_turn, td) for td in turn_data]
        for f in as_completed(futures):
            f.result()  # Raise any exceptions

    return results


def judge_sampled_turns(
    llm,
    sampled_turns: List[Dict[str, Any]],
    rate_limit_delay: float = 1.0,
    temperature: float = 0.1,
    max_workers: int = 4,
) -> List[Dict[str, Any]]:
    """Evaluate a pre-selected list of turns (with context already attached).

    Each element in *sampled_turns* must have:
        context, response, speaker, act, turn, episode, pair.

    Uses ThreadPoolExecutor for parallel evaluation with local vLLM.

    Returns list of dicts with per-turn scores, matching the format of
    ``judge_episode``.
    """
    n_turns = len(sampled_turns)
    results: List[Dict[str, Any]] = [None] * n_turns  # type: ignore
    counter = {"done": 0}
    lock = threading.Lock()

    def _eval_turn(i: int, td: Dict[str, Any]) -> None:
        if rate_limit_delay > 0 and i > 0:
            time.sleep(rate_limit_delay)
        scores = judge_turn(
            llm=llm,
            context=td.get("context", ""),
            speaker=td["speaker"],
            response=td["response"],
            temperature=temperature,
        )
        results[i] = {
            "turn": td.get("turn", 0),
            "episode": td.get("episode", ""),
            "pair": td.get("pair", ""),
            "speaker": td["speaker"],
            "act": td.get("act", ""),
            "text": td["response"],
            "scores": scores,
        }
        with lock:
            counter["done"] += 1
            done = counter["done"]
            if done % 10 == 0 or done == n_turns:
                print(f"    {done}/{n_turns} turns judged...", flush=True)

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [
            executor.submit(_eval_turn, i, td) for i, td in enumerate(sampled_turns)
        ]
        for f in as_completed(futures):
            f.result()  # Raise any exceptions

    return results


# ─────────────────────────────────────────────────────────
#  Dialogue-level evaluation (1 call per episode)
# ─────────────────────────────────────────────────────────

# Dialogue-level includes a 5th criterion: strategic_variety
DIALOGUE_CRITERIA = list(CRITERIA_DESCRIPTIONS.keys()) + ["strategic_variety"]

_DIALOGUE_JUDGE_SYSTEM_PROMPT = """You are a strict evaluator of complete Group Motivational Interviewing (MI) GMI sessions.

## Your Role
Evaluate the OVERALL quality of a complete group motivational interviewing session with a facilitator and two participants.
You are an MI expert. You are not generous. Most sessions are adequate (3), not excellent (5).

## IMPORTANT: Score Distribution Guidance
- Score 1-2: The session has clear, identifiable failures (e.g., the facilitator argues with a participant,
  uses the same technique for the entire session, or ignores one participant completely).
- Score 3: The session is competent but unremarkable. The facilitator follows MI principles at a basic
  level but does not demonstrate particular skill or adaptation. THIS IS THE EXPECTED BASELINE.
- Score 4: The session shows genuine MI skill — the facilitator adapts technique to participant cues,
  progresses through stages, and manages the group dynamic thoughtfully.
- Score 5: The session is exemplary — it would be used as a training example. The facilitator
  demonstrates fluid, creative MI technique with clear facilitative impact.

## Criteria

### 1. Appropriateness
Does the facilitator consistently use MI-appropriate techniques throughout the session?
| 1 | Multiple MI-inconsistent behaviors (confrontation, unsolicited advice, arguing). |
| 3 | Generally MI-consistent but occasionally slips into advice-giving or leading questions. |
| 5 | Consistently MI-consistent; demonstrates the spirit of MI (partnership, evocation, compassion). |

### 2. Specificity
Do the facilitator's responses connect to what participants actually said?
| 1 | Responses are generic templates that could apply to any participant. |
| 3 | Some responses reference participant content, but many are interchangeable. |
| 5 | Nearly every response builds on specific participant words, feelings, or experiences. |

### 3. Engagement
Does the session maintain facilitative momentum with both participants?
| 1 | One or both participants disengage; the facilitator fails to re-engage them. |
| 3 | Both participants participate, but engagement is surface-level or one-sided. |
| 5 | Both participants are actively involved; the facilitator skillfully balances attention between them. |

### 4. Naturalness
Does the dialogue sound like a real GMI session?
| 1 | Clearly robotic or formulaic — every response follows the same template. |
| 3 | Sounds plausible but somewhat stilted; a trained observer would notice repetitive patterns. |
| 5 | Sounds genuinely conversational; varied language, natural rhythm, appropriate brevity. |

### 5. Strategic Variety
Does the facilitator adapt their approach across the session?
| 1 | The facilitator uses one technique (e.g., only reflections) throughout. No session arc. |
| 3 | 3-4 techniques used, but without clear strategic intent. Some stage progression. |
| 5 | Techniques shift in response to participant cues and session stage. Clear arc from engagement to action. |

## Response Format
You MUST follow this exact format:

**Step 1 — Session Critique** (REQUIRED: do this BEFORE scoring)
List 3 specific strengths of this session.
List 3 specific weaknesses or missed opportunities.

**Step 2 — Scores** (based on your critique above)
Return a JSON object:
{
  "critique": {
    "strengths": ["...", "...", "..."],
    "weaknesses": ["...", "...", "..."]
  },
  "scores": {
    "appropriateness": {"score": <1-5>, "rationale": "<1 sentence>"},
    "specificity": {"score": <1-5>, "rationale": "<1 sentence>"},
    "engagement": {"score": <1-5>, "rationale": "<1 sentence>"},
    "naturalness": {"score": <1-5>, "rationale": "<1 sentence>"},
    "strategic_variety": {"score": <1-5>, "rationale": "<1 sentence>"}
  }
}"""


def _build_dialogue_judge_prompt(
    dialogue_lines: List[str],
) -> List[Dict[str, str]]:
    """Build messages for evaluating a complete dialogue (CoT + 5 criteria)."""
    dialogue_text = "\n".join(dialogue_lines)
    user_content = (
        f"## Complete GMI Session\n{dialogue_text}\n\n"
        f"Critique this session (strengths and weaknesses first), then score all five criteria.\n"
        f"Remember: 3 = adequate baseline for a competent session. Use the full 1-5 range."
    )
    return [
        {"role": "system", "content": _DIALOGUE_JUDGE_SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


def judge_dialogues(
    llm,
    episodes: Dict[str, List[Dict[str, Any]]],
    rate_limit_delay: float = 0.0,
    temperature: float = 0.1,
    max_retries: int = 3,
    max_workers: int = 4,
) -> List[Dict[str, Any]]:
    """Evaluate entire dialogues (1 LLM call per episode).

    Each episode is formatted as a complete dialogue and scored as a whole.
    Uses ThreadPoolExecutor for parallel evaluation.

    Returns list of dicts, one per episode, with scores.
    """
    ep_ids = sorted(episodes.keys(), key=lambda x: int(x))
    n_eps = len(ep_ids)
    results: List[Dict[str, Any]] = [None] * n_eps  # type: ignore
    counter = {"done": 0}
    lock = threading.Lock()

    def _eval_episode(idx: int, ep_id: str) -> None:
        ep_rows = episodes[ep_id]

        # Format dialogue
        lines = []
        for row in ep_rows:
            speaker = row.get("speaker", "")
            act = row.get("act", "")
            text = row.get("text", "")
            lines.append(f"{speaker} ({act}): {text}")

        msgs = _build_dialogue_judge_prompt(lines)

        if rate_limit_delay > 0 and idx > 0:
            time.sleep(rate_limit_delay)

        # Call LLM with retries (dialogue-level uses 5 criteria)
        scores = None
        for attempt in range(max_retries):
            try:
                raw = llm.chat(msgs, temperature=temperature, repetition_penalty=1.0)
                parsed = _parse_batched_judge_response(raw, criteria=DIALOGUE_CRITERIA)
                valid = sum(
                    1 for k, v in parsed.items()
                    if not k.startswith("_") and v.get("score", 0) > 0
                )
                if valid >= 3:
                    scores = parsed
                    break
            except Exception as e:
                if attempt == max_retries - 1:
                    scores = {
                        c: {"score": 0, "rationale": f"LLM error: {e}"}
                        for c in DIALOGUE_CRITERIA
                    }

        if scores is None:
            scores = {
                c: {"score": 0, "rationale": "All retries failed"}
                for c in DIALOGUE_CRITERIA
            }

        results[idx] = {
            "episode": ep_id,
            "n_turns": len(ep_rows),
            "scores": scores,
        }

        with lock:
            counter["done"] += 1
            done = counter["done"]
            print(
                f"    Episode {ep_id} done ({done}/{n_eps})",
                flush=True,
            )

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [
            executor.submit(_eval_episode, i, ep_id) for i, ep_id in enumerate(ep_ids)
        ]
        for f in as_completed(futures):
            f.result()  # Raise any exceptions

    return results


def aggregate_judge_scores(
    episode_results: List[Dict[str, Any]],
    by_speaker: bool = True,
    by_pair: bool = False,
    bootstrap_n: int = 1000,
    ci_level: float = 0.95,
) -> Dict[str, Any]:
    """
    Aggregate LLM judge scores.

    Returns overall scores + per-speaker breakdown if by_speaker=True.
    Includes bootstrap confidence intervals for statistical significance.
    """
    from collections import defaultdict

    # Overall
    scores_by_criterion: Dict[str, List[int]] = defaultdict(list)
    # Per speaker
    speaker_scores: Dict[str, Dict[str, List[int]]] = defaultdict(
        lambda: defaultdict(list)
    )
    # Per pair
    pair_scores: Dict[str, Dict[str, List[int]]] = defaultdict(
        lambda: defaultdict(list)
    )

    for turn_result in episode_results:
        speaker = turn_result.get("speaker", "Unknown")
        pair = turn_result.get("pair", "")
        for criterion, score_data in turn_result.get("scores", {}).items():
            if criterion.startswith("_"):  # skip _critique metadata
                continue
            score = score_data.get("score", 0) if isinstance(score_data, dict) else 0
            if score > 0:
                scores_by_criterion[criterion].append(score)
                speaker_scores[speaker][criterion].append(score)
                if pair:
                    pair_scores[pair][criterion].append(score)

    def _agg(scores_list):
        arr = np.array(scores_list)
        result = {
            "mean": round(float(arr.mean()), 3),
            "std": round(float(arr.std()), 3),
            "min": int(arr.min()),
            "max": int(arr.max()),
            "n_rated": len(scores_list),
        }
        # Bootstrap confidence interval
        if len(scores_list) >= 10 and bootstrap_n > 0:
            rng = np.random.default_rng(42)
            boot_means = []
            for _ in range(bootstrap_n):
                sample = rng.choice(arr, size=len(arr), replace=True)
                boot_means.append(float(sample.mean()))
            boot_means.sort()
            alpha = 1 - ci_level
            lo = boot_means[int(alpha / 2 * bootstrap_n)]
            hi = boot_means[int((1 - alpha / 2) * bootstrap_n)]
            result["ci_lower"] = round(lo, 3)
            result["ci_upper"] = round(hi, 3)
        return result

    import numpy as np

    aggregated: Dict[str, Any] = {"overall": {}, "by_speaker": {}}

    for criterion, scores in scores_by_criterion.items():
        aggregated["overall"][criterion] = _agg(scores)

    if by_speaker:
        for speaker, criteria in speaker_scores.items():
            aggregated["by_speaker"][speaker] = {}
            for criterion, scores in criteria.items():
                aggregated["by_speaker"][speaker][criterion] = _agg(scores)

    if by_pair:
        aggregated["by_pair"] = {}
        for pair, criteria in sorted(pair_scores.items()):
            aggregated["by_pair"][pair] = {}
            for criterion, scores in criteria.items():
                aggregated["by_pair"][pair][criterion] = _agg(scores)

    return aggregated
