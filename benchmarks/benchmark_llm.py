#!/usr/bin/env python3
"""
benchmark_llm.py — Pure-LLM Group Motivational Interviewing Benchmark

Three LLM agents interact: 1 Facilitator + 2 Participants.
The facilitator autonomously selects its dialogue act via an LLM call,
then generates the utterance. Each participant responds in round-robin.

Usage:
python benchmarks/benchmark_llm.py --turns 30 --theme "Diet change" --episodes 6
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import os
import pathlib
import random
import sys
import time
from datetime import datetime
from typing import Dict, List, Optional

_PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PROJECT_ROOT / "src"))
sys.path.insert(0, str(_PROJECT_ROOT))

from dotenv import load_dotenv
from rich.console import Console
from rich.text import Text

from gmit.agents.participant import Participant
from gmit.agents.taxonomy import (
    FACILITATOR_ACTS,
    ParticipantAct,
    ParticipantStyle,
    ParticipantType,
    FacilitatorAct,
    normalize_participant_category,
)
from gmit.agents.facilitator_nlg import generate_facilitator_utterance
from gmit.utils.fewshot import load_participant_fewshot
from gmit.utils.llm_router import LLMRouter

console = Console()

# ─────────────────────── LLM-based Facilitator Act Selector ───────────────────────

_ACT_CATALOG = "\n".join(
    f"- {act.full_name}: {act.description}"
    for act in FACILITATOR_ACTS
    if act != FacilitatorAct.NO_ACT
)

_FACILITATOR_ACT_SYSTEM = f"""You are a Group Motivational Interviewing (GMI) facilitator.
Your spirit is a Partnership, built on Acceptance, Compassion, and Evocation.

## YOUR PERSONA
- You are choosing the NEXT facilitator dialogue act, not writing the full response.
- Group: The group is small: only "Participant A" and "Participant B".
- Focus: Focus on positives, solutions, and the future more than on problems or the past.

## AVAILABLE DIALOGUE ACTS
{_ACT_CATALOG}

## INSTRUCTIONS
1. Read the conversation context.
2. Choose the SINGLE most appropriate dialogue act from the list above.
3. GOAL: Elicit "Change Talk" (reasons/desire to change) and reduce "Sustain Talk" (reasons to stay the same).
4. Prefer acts that move the session forward without becoming formulaic.
5. If the session is just starting, select "Greeting or Closing".

You MUST reply with ONLY a JSON object:
{{
  "act": "<exact act name>"
}}
"""


def _select_facilitator_act(
    llm: LLMRouter, context: str, theme: str, turn_idx: int = 0
) -> FacilitatorAct:
    """
    Choose the next facilitator act, leaving surface realization to facilitator_nlg.
    """
    sys_prompt = _FACILITATOR_ACT_SYSTEM
    if turn_idx > 15:
        sys_prompt += (
            "\n\n[LATE STAGE WARNING]: The session is advanced. "
            "Favor brief closing-oriented or planning-oriented acts when appropriate."
        )

    msgs = [
        {"role": "system", "content": sys_prompt},
        {
            "role": "user",
            "content": f"Theme: {theme}\nContext (Last 10 turns):\n{context}\n\nNext facilitator act (JSON):",
        },
    ]

    for attempt in range(3):
        try:
            raw = llm.chat(msgs, temperature=0.4)
            # Clean up potential markdown
            raw = raw.strip()
            if raw.startswith("```"):
                raw = raw.split("\n", 1)[-1].rsplit("```", 1)[0].strip()

            obj = json.loads(raw)
            act_name = obj.get("act", "")

            # Find matching act enum
            chosen_act = FacilitatorAct.BACKCHANNEL  # Default
            # Exact match
            for act in FACILITATOR_ACTS:
                if act.full_name.lower() == act_name.lower():
                    chosen_act = act
                    break
            else:
                # Fuzzy match
                for act in FACILITATOR_ACTS:
                    if (
                        act_name.lower() in act.full_name.lower()
                        or act.full_name.lower() in act_name.lower()
                    ):
                        chosen_act = act
                        break
            return chosen_act

        except Exception as e:
            if attempt == 2:
                console.print(f"[yellow]Facilitator act selection failed: {e}[/yellow]")

    return FacilitatorAct.BACKCHANNEL


# ─────────────────────── GMI Stage Estimation ───────────────────────

GMI_STAGES = ["Engaging", "Focusing", "Evoking", "Planning", "Termination"]

_STAGE_SYSTEM = """You are a GMI stage classifier. Based on the conversation context,
identify the current GMI stage. Reply with ONLY one of: Engaging, Focusing, Evoking, Planning, Termination."""


def _estimate_stage(llm: LLMRouter, context: str) -> str:
    """Simple LLM-based GMI stage estimation."""
    msgs = [
        {"role": "system", "content": _STAGE_SYSTEM},
        {"role": "user", "content": f"Conversation:\n{context}\n\nCurrent stage:"},
    ]
    try:
        raw = llm.chat(msgs, temperature=0.2).strip()
        for stage in GMI_STAGES:
            if stage.lower() in raw.lower():
                return stage
    except Exception:
        pass
    return "Engaging"


# ─────────────────────── Main Benchmark Loop ───────────────────────


def run_episode(
    episode_id: int,
    theme: str,
    turns: int,
    participant_a_type: ParticipantType,
    participant_b_type: ParticipantType,
    participant_style: ParticipantStyle,
    llm_participants: LLMRouter,
    llm_facilitator: LLMRouter,
    llm_stage: Optional[LLMRouter],
    prompt_dir: Optional[pathlib.Path],
    participant_fewshot_k: Optional[int] = None,
    use_readiness: bool = False,
    open_persona_version: str = "v1",
    silent: bool = False,
) -> List[Dict]:
    """Run a single GMI episode with 3 LLM agents. Returns list of DA rows."""

    participant_a = Participant(
        name="Participant A",
        participant_type=participant_a_type,
        llm=llm_participants,
        style=participant_style,
        use_readiness=use_readiness,
        open_persona_version=open_persona_version,
    )
    participant_b = Participant(
        name="Participant B",
        participant_type=participant_b_type,
        llm=llm_participants,
        style=participant_style,
        use_readiness=use_readiness,
        open_persona_version=open_persona_version,
    )
    participant_fewshot = load_participant_fewshot(participant_style.value, k=participant_fewshot_k)

    context: List[str] = []
    da_rows: List[Dict] = []
    who_next = "A"  # Alternate participants
    recent_t_acts: List[str] = []  # Track facilitator acts for reactance/readiness

    if not silent:
        console.print()
        console.rule(
            f"[bold cyan]Episode {episode_id}: "
            f"{participant_a_type.name} + {participant_b_type.name}[/bold cyan]"
        )

    for turn in range(turns):
        # Truncate context to last 10 turns to prevent "context contamination"
        full_ctx = "\n".join(context[-10:])

        # ─── Facilitator turn ───
        if turn == 0:
            act = FacilitatorAct.GREET_CLOSE
            t_text = (
                "Welcome, everyone. I'm glad you're here today. "
                "Let's start by hearing a bit about what brings each of you in."
            )
        else:
            act = _select_facilitator_act(llm_facilitator, full_ctx, theme, turn_idx=turn)
            t_text = generate_facilitator_utterance(
                llm=llm_facilitator,
                context=full_ctx,
                act=act,
                theme=theme,
                prompt_dir=prompt_dir,
                prev_acts=recent_t_acts[-3:],
            )

        context.append(f"Facilitator ({act.full_name}): {t_text}")
        recent_t_acts.append(act.full_name)

        # Estimate stage (optional)
        stage = (
            _estimate_stage(llm_stage, "\n".join(context[-30:]))
            if llm_stage
            else "Unknown"
        )

        if not silent:
            _render_turn(
                "Facilitator", act.full_name, t_text, turn, stage, is_facilitator=True
            )

        da_rows.append(
            {
                "episode": episode_id,
                "turn": turn,
                "speaker": "Facilitator",
                "act": act.full_name,
                "text": t_text,
                "stage": stage,
                "participant_a_type": participant_a_type.name,
                "participant_b_type": participant_b_type.name,
            }
        )

        # ─── Participant turn ───
        participant = participant_a if who_next == "A" else participant_b
        participant_name = f"Participant {who_next}"

        full_ctx = "\n".join(context[-30:])
        participant.update_readiness(act.full_name, recent_facilitator_acts=recent_t_acts[-10:])
        try:
            out = participant.next(
                context=full_ctx,
                n_turn=turn,
                total_turns=turns,
                theme=theme,
                fewshot_pairs=participant_fewshot,
                recent_facilitator_acts=recent_t_acts[-10:],
            )
            p_cat = out.get("category", "Backchannel")
            p_text = out.get("text", "...")
        except Exception as e:
            console.print(f"[red]{participant_name} LLM error: {e}[/red]")
            p_cat = "Backchannel"
            p_text = "..."

        context.append(f"{participant_name} ({p_cat}): {p_text}")

        # Re-estimate stage after participant speaks
        stage = (
            _estimate_stage(llm_stage, "\n".join(context[-30:]))
            if llm_stage
            else "Unknown"
        )

        if not silent:
            _render_turn(participant_name, p_cat, p_text, turn, stage)

        da_rows.append(
            {
                "episode": episode_id,
                "turn": turn,
                "speaker": participant_name,
                "act": p_cat,
                "text": p_text,
                "stage": stage,
                "participant_a_type": participant_a_type.name,
                "participant_b_type": participant_b_type.name,
            }
        )

        # Alternate participants
        who_next = "B" if who_next == "A" else "A"

    return da_rows


def _render_turn(
    speaker: str, act: str, text: str, turn: int, stage: str, is_facilitator: bool = False
):
    """Pretty-print a single turn."""
    color = "bold green" if is_facilitator else "white"
    stage_color = "dim yellow"
    line = Text()
    line.append(f"  T{turn:02d} ", style="dim")
    line.append(f"[{stage}] ", style=stage_color)
    line.append(f"{speaker} ", style=color)
    line.append(f"({act})", style="dim cyan")
    line.append(f": {text[:200]}", style="white")
    console.print(line)


# ─────────────────────── Metrics ───────────────────────


def compute_metrics(da_rows: List[Dict]) -> Dict:
    """Compute summary metrics from a set of DA rows."""
    facilitator_acts = [r["act"] for r in da_rows if r["speaker"] == "Facilitator"]
    participant_acts = [r["act"] for r in da_rows if r["speaker"] != "Facilitator"]

    # Facilitator act distribution
    t_dist: Dict[str, int] = {}
    for a in facilitator_acts:
        t_dist[a] = t_dist.get(a, 0) + 1

    # Participant act distribution
    p_dist: Dict[str, int] = {}
    for a in participant_acts:
        p_dist[a] = p_dist.get(a, 0) + 1

    # Change/sustain talk ratios must use taxonomy labels, not substring matches:
    # sustain talk labels also contain "future".
    normalized_participant_acts = [normalize_participant_category(a) for a in participant_acts]
    change_talk = sum(
        1 for a in normalized_participant_acts if a == ParticipantAct.CHANGE_FUTURE
    )
    sustain_talk = sum(
        1 for a in normalized_participant_acts if a == ParticipantAct.SUSTAIN_FUTURE
    )
    total_participant = len(participant_acts) or 1

    # Stage progression (unique stages visited in order)
    stages = [r["stage"] for r in da_rows]
    unique_stages_visited = []
    for s in stages:
        if not unique_stages_visited or unique_stages_visited[-1] != s:
            unique_stages_visited.append(s)

    # Act diversity
    unique_t_acts = len(set(facilitator_acts))

    return {
        "total_turns": len(da_rows),
        "facilitator_act_distribution": t_dist,
        "participant_act_distribution": p_dist,
        "facilitator_act_diversity": unique_t_acts,
        "change_talk_ratio": change_talk / total_participant,
        "sustain_talk_ratio": sustain_talk / total_participant,
        "stage_progression": unique_stages_visited,
        "final_stage": stages[-1] if stages else "Unknown",
    }


# ─────────────────────── Entry Point ───────────────────────


def main():
    load_dotenv()

    parser = argparse.ArgumentParser(
        description="Pure-LLM GMI Benchmark: 3 agents interact for evaluation"
    )
    parser.add_argument("--turns", type=int, default=30, help="Turns per episode")
    parser.add_argument("--theme", type=str, default="Diet change")
    parser.add_argument(
        "--episodes",
        type=int,
        default=60,
        help="Total episodes (10 per pair × 6 pairs)",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--llm-provider", type=str, default="mistral")
    parser.add_argument(
        "--llm-model-participants", type=str, default="mistral-small-latest"
    )
    parser.add_argument(
        "--llm-model-facilitator", type=str, default="mistral-small-latest"
    )
    parser.add_argument("--llm-model-stage", type=str, default="mistral-small-latest")
    parser.add_argument("--llm-base-url", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default="./benchmark_results")
    parser.add_argument("--silent", action="store_true", help="Suppress console output")
    parser.add_argument(
        "--no-stage", action="store_true", help="Disable GMI stage estimation"
    )
    parser.add_argument("--prompt-dir", type=str, default=None)
    parser.add_argument(
        "--participant-style",
        type=str,
        default=ParticipantStyle.GMIT.value,
        choices=[s.value for s in ParticipantStyle],
        help="Participant simulator style: your GMIT-style simulator or DREAM-style baseline",
    )
    parser.add_argument(
        "--participant-fewshot-k",
        type=int,
        default=None,
        help="Optional cap on the number of participant few-shot examples to include",
    )
    parser.add_argument(
        "--use-readiness",
        action="store_true",
        help="Enable readiness/reactance prompt injection for participants",
    )
    parser.add_argument(
        "--open-persona-version",
        type=str,
        default="v1",
        choices=["v1", "v2"],
        help="OPEN participant persona variant to use",
    )
    args = parser.parse_args()

    random.seed(args.seed)
    participant_style = ParticipantStyle(args.participant_style)

    # --- Output directory ---
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = pathlib.Path(args.output_dir) / f"llm_benchmark_{participant_style.value}_{ts}"
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- Build LLM routers ---
    def _key(env_var: str) -> Optional[str]:
        k = os.environ.get(env_var, "").strip()
        return k if k else None

    llm_participants = LLMRouter(
        provider=args.llm_provider,
        model=args.llm_model_participants,
        api_key=_key("PARTICIPANT_A_API_KEY") or _key("MISTRAL_API_KEY"),
        base_url=args.llm_base_url,
    )
    llm_facilitator = LLMRouter(
        provider=args.llm_provider,
        model=args.llm_model_facilitator,
        api_key=_key("FACILITATOR_API_KEY") or _key("MISTRAL_API_KEY"),
        base_url=args.llm_base_url,
    )
    llm_stage = (
        None
        if args.no_stage
        else LLMRouter(
            provider=args.llm_provider,
            model=args.llm_model_stage,
            api_key=_key("STAGE_API_KEY") or _key("MISTRAL_API_KEY"),
            base_url=args.llm_base_url,
        )
    )

    prompt_dir = pathlib.Path(args.prompt_dir) if args.prompt_dir else None

    participant_fewshot_k = (
        args.participant_fewshot_k if args.participant_fewshot_k and args.participant_fewshot_k > 0 else None
    )

    # --- Participant pair schedule (round-robin over all 6 combinations) ---
    all_pairs = list(itertools.combinations_with_replacement(list(ParticipantType), 2))

    all_da_rows: List[Dict] = []
    per_episode_metrics: List[Dict] = []

    console.rule("[bold magenta]Pure-LLM GMI Benchmark[/bold magenta]")
    console.print(f"  Theme: {args.theme}")
    console.print(f"  Turns/episode: {args.turns}")
    console.print(f"  Episodes: {args.episodes}")
    console.print(f"  Model (participants): {args.llm_model_participants}")
    console.print(f"  Model (facilitator): {args.llm_model_facilitator}")
    console.print(
        f"  Participant few-shot examples: {participant_fewshot_k if participant_fewshot_k is not None else 'all'}"
    )
    console.print(f"  Use readiness: {args.use_readiness}")
    console.print(f"  OPEN persona version: {args.open_persona_version}")
    console.print(f"  Output: {out_dir}")
    console.print()

    for ep in range(args.episodes):
        pair = all_pairs[ep % len(all_pairs)]
        pA_type, pB_type = pair

        t0 = time.time()
        da_rows = run_episode(
            episode_id=ep,
            theme=args.theme,
            turns=args.turns,
            participant_a_type=pA_type,
            participant_b_type=pB_type,
            participant_style=participant_style,
            llm_participants=llm_participants,
            llm_facilitator=llm_facilitator,
            llm_stage=llm_stage,
            prompt_dir=prompt_dir,
            participant_fewshot_k=participant_fewshot_k,
            use_readiness=args.use_readiness,
            open_persona_version=args.open_persona_version,
            silent=args.silent,
        )
        elapsed = time.time() - t0

        all_da_rows.extend(da_rows)

        metrics = compute_metrics(da_rows)
        metrics["episode"] = ep
        metrics["pair"] = f"{pA_type.name}+{pB_type.name}"
        metrics["elapsed_sec"] = round(elapsed, 1)
        per_episode_metrics.append(metrics)

        console.print(
            f"\n  [dim]Episode {ep} ({pA_type.name}+{pB_type.name}): "
            f"{elapsed:.0f}s, final_stage={metrics['final_stage']}, "
            f"change_talk={metrics['change_talk_ratio']:.2f}[/dim]\n"
        )

    # --- Save CSV ---
    csv_path = out_dir / "dialogue_acts.csv"
    if all_da_rows:
        fieldnames = list(all_da_rows[0].keys())
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(all_da_rows)
    console.print(f"[green]Saved {len(all_da_rows)} DA rows → {csv_path}[/green]")

    # --- Save metrics ---
    metrics_path = out_dir / "metrics.json"
    # Convert dicts to serializable
    serializable = []
    for m in per_episode_metrics:
        s = {k: v for k, v in m.items()}
        serializable.append(s)

    # Aggregate metrics
    aggregate = {
        "total_episodes": args.episodes,
        "total_turns": sum(m.get("total_turns", 0) for m in per_episode_metrics),
        "avg_change_talk": (
            sum(m.get("change_talk_ratio", 0) for m in per_episode_metrics)
            / max(1, len(per_episode_metrics))
        ),
        "avg_sustain_talk": (
            sum(m.get("sustain_talk_ratio", 0) for m in per_episode_metrics)
            / max(1, len(per_episode_metrics))
        ),
        "avg_facilitator_act_diversity": (
            sum(m.get("facilitator_act_diversity", 0) for m in per_episode_metrics)
            / max(1, len(per_episode_metrics))
        ),
    }

    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump({"aggregate": aggregate, "episodes": serializable}, f, indent=2)
    console.print(f"[green]Saved metrics → {metrics_path}[/green]")

    # --- Print summary ---
    console.print()
    console.rule("[bold magenta]Benchmark Summary[/bold magenta]")
    console.print(f"  Episodes: {aggregate['total_episodes']}")
    console.print(f"  Total DA rows: {aggregate['total_turns']}")
    console.print(f"  Avg change-talk ratio: {aggregate['avg_change_talk']:.3f}")
    console.print(f"  Avg sustain-talk ratio: {aggregate['avg_sustain_talk']:.3f}")
    console.print(
        f"  Avg facilitator act diversity: {aggregate['avg_facilitator_act_diversity']:.1f}"
    )
    console.print()


if __name__ == "__main__":
    main()
