# src/gmit/env/reward.py
from __future__ import annotations

import csv
import pathlib
import string
from enum import Enum
from typing import Dict, List, Optional, Set, Tuple

# Import necessary enums and functions from other modules
from gmit.agents.taxonomy import ParticipantAct, FacilitatorAct, participant_act_to_valence


# Define GMIStage Enum
class GMIStage(Enum):
    ENGAGING = 0
    EXPLORING = 1
    BROADENING = 2
    MOVING_TO_ACTION = 3
    TERMINATION = 4


NUM_GMI_STAGES = len(GMIStage)  # Define NUM_GMI_STAGES here


BASE_REWARD_PROFILE = "baseline"
REWARD_PROFILE_OVERRIDES: Dict[str, Dict[str, float | str]] = {
    "baseline": {},
    "repeat_stronger": {
        "repeat_delta": 0.15,
    },
    "outcome_gated": {
        "strat_gate_mode": "participant_valence",
        "strat_scale_nonpositive": 0.25,
        "strat_scale_low": 0.5,
        "strat_scale_medium": 0.75,
    },
    "combined_v2": {
        "repeat_delta": 0.15,
        "strat_gate_mode": "participant_valence",
        "strat_scale_nonpositive": 0.25,
        "strat_scale_low": 0.5,
        "strat_scale_medium": 0.75,
    },
    "transition_aware_v3": {
        "repeat_delta": 0.15,
        "strat_gate_mode": "participant_valence",
        "strat_scale_nonpositive": 0.25,
        "strat_scale_low": 0.5,
        "strat_scale_medium": 0.75,
        "stage_gate_mode": "participant_valence",
        "stage_scale_nonpositive": 0.0,
        "stage_scale_low": 0.25,
        "stage_scale_medium": 0.6,
        "forward_adjacent_bonus_mode": "participant_valence",
        "forward_adjacent_min_valence": 0.5,
        "forward_adjacent_scale": 1.0,
    },
    "outcome_focused_v1": {
        # r_out is the primary signal (no override needed, default alpha/valence)
        # r_strat: tiny shaping, only for early exploration guidance
        "beta": 0.05,
        "beta_floor": 0.05,
        "beta_anneal_end_epoch": 0,
        # r_stage: reward forward only, no regression penalty
        "stage_regression_scale": 0.0,
        # repeat penalty: exponential, uncapped (streak=4 → -1.0)
        "repeat_delta": 0.25,
        "repeat_penalty_mode": "exponential",
        "repeat_penalty_cap": 0,  # 0 = no cap
    },
    "ct_focused_v1": {
        # Keep the outcome-focused structure, but explicitly reward change-talk
        # emergence earlier in the session instead of discounting it by stage.
        "beta": 0.05,
        "beta_floor": 0.05,
        "beta_anneal_end_epoch": 0,
        "stage_regression_scale": 0.0,
        "repeat_delta": 0.25,
        "repeat_penalty_mode": "exponential",
        "repeat_penalty_cap": 0,  # 0 = no cap
        "gate_change_future_by_stage": False,
        "outcome_scale_change_future": 1.5,
        "outcome_scale_new_perspect": 1.5,
    },
    "ct_reflect_v1": {
        # Preserve the ct-focused objective, but strengthen early-stage
        # reflective MI shaping without changing r_out or r_stage.
        "beta": 0.15,
        "beta_floor": 0.15,
        "beta_anneal_end_epoch": 0,
        "stage_regression_scale": 0.0,
        "repeat_delta": 0.25,
        "repeat_penalty_mode": "exponential",
        "repeat_penalty_cap": 0,
        "gate_change_future_by_stage": False,
        "outcome_scale_change_future": 1.5,
        "outcome_scale_new_perspect": 1.5,
        # Positive-only stage-sensitive shaping.
        "reflection_bonus_engaging": 0.08,
        "reflection_bonus_exploring": 0.08,
        "reflection_bonus_broadening": 0.04,
        "empathic_bonus_engaging": 0.04,
        "empathic_bonus_exploring": 0.03,
        "ask_emotion_bonus_engaging": 0.03,
        "ask_emotion_bonus_exploring": 0.03,
    },
    "ct_reflect_v2": {
        # Keep ct_reflect_v1 structure intact, but make reflective acts
        # materially more attractive without changing r_out or r_stage.
        "beta": 0.15,
        "beta_floor": 0.15,
        "beta_anneal_end_epoch": 0,
        "stage_regression_scale": 0.0,
        "repeat_delta": 0.25,
        "repeat_penalty_mode": "exponential",
        "repeat_penalty_cap": 0,
        "gate_change_future_by_stage": False,
        "outcome_scale_change_future": 1.5,
        "outcome_scale_new_perspect": 1.5,
        # Stronger positive-only reflective shaping.
        "reflection_bonus_engaging": 0.20,
        "reflection_bonus_exploring": 0.18,
        "reflection_bonus_broadening": 0.10,
        "reflection_bonus_moving_to_action": 0.03,
        "empathic_bonus_engaging": 0.10,
        "empathic_bonus_exploring": 0.08,
        "empathic_bonus_broadening": 0.05,
        "empathic_bonus_moving_to_action": 0.02,
        "ask_emotion_bonus_engaging": 0.05,
        "ask_emotion_bonus_exploring": 0.04,
        "ask_emotion_bonus_broadening": 0.02,
    },
    "ct_reflect_v3": {
        # Preserve the ct-focused objective, but bias more cleanly toward
        # reflection-heavy MI behavior rather than raising question-like acts.
        # Keep r_out and r_stage unchanged; only adjust positive act shaping.
        "beta": 0.15,
        "beta_floor": 0.15,
        "beta_anneal_end_epoch": 0,
        "stage_regression_scale": 0.0,
        "repeat_delta": 0.25,
        "repeat_penalty_mode": "exponential",
        "repeat_penalty_cap": 0,
        "gate_change_future_by_stage": False,
        "outcome_scale_change_future": 1.5,
        "outcome_scale_new_perspect": 1.5,
        # Stronger reflection bonus in early stages.
        "reflection_bonus_engaging": 0.28,
        "reflection_bonus_exploring": 0.24,
        # Keep broadening bonus moderate to avoid simply lingering longer.
        "reflection_bonus_broadening": 0.08,
        "reflection_bonus_moving_to_action": 0.00,
        # Keep empathic reactions mildly positive, but weaker than reflections.
        "empathic_bonus_engaging": 0.08,
        "empathic_bonus_exploring": 0.06,
        "empathic_bonus_broadening": 0.03,
        "empathic_bonus_moving_to_action": 0.00,
        # Do not add extra reward to question-like acts in this variant.
        "ask_emotion_bonus_engaging": 0.00,
        "ask_emotion_bonus_exploring": 0.00,
        "ask_emotion_bonus_broadening": 0.00,
        "ask_emotion_bonus_moving_to_action": 0.00,
    },
    "ct_reflect_v4": {
        # Stronger reflection-only stress test.
        #
        # Goal: push the policy more decisively toward REFLECTION in early
        # stages without re-introducing question-like bonuses. This is mainly
        # for probing whether weaker backbones (especially Mistral 7B) can be
        # pulled out of plan/solution shortcuts, and whether stronger
        # backbones (especially Qwen) can retain a more reflective balance.
        #
        # We still leave r_out and r_stage untouched so comparisons remain
        # interpretable against ct_reflect_v3.
        "beta": 0.15,
        "beta_floor": 0.15,
        "beta_anneal_end_epoch": 0,
        "stage_regression_scale": 0.0,
        "repeat_delta": 0.25,
        "repeat_penalty_mode": "exponential",
        "repeat_penalty_cap": 0,
        "gate_change_future_by_stage": False,
        "outcome_scale_change_future": 1.5,
        "outcome_scale_new_perspect": 1.5,
        # Further increase reflection incentives in ENGAGING/EXPLORING.
        "reflection_bonus_engaging": 0.40,
        "reflection_bonus_exploring": 0.34,
        # Keep later-stage reflection bonuses smaller to avoid simply holding
        # the conversation shallow for reward farming.
        "reflection_bonus_broadening": 0.06,
        "reflection_bonus_moving_to_action": 0.00,
        # Empathic reactions remain mildly positive, but clearly secondary to
        # pure reflections.
        "empathic_bonus_engaging": 0.08,
        "empathic_bonus_exploring": 0.06,
        "empathic_bonus_broadening": 0.02,
        "empathic_bonus_moving_to_action": 0.00,
        # Keep question-like bonuses disabled.
        "ask_emotion_bonus_engaging": 0.00,
        "ask_emotion_bonus_exploring": 0.00,
        "ask_emotion_bonus_broadening": 0.00,
        "ask_emotion_bonus_moving_to_action": 0.00,
    },
    "transition_aware_v4": {
        "repeat_delta": 0.15,
        "repeat_penalty_mode": "exponential",
        "repeat_penalty_cap": 1.0,
        "strat_gate_mode": "participant_valence",
        "strat_scale_nonpositive": 0.25,
        "strat_scale_low": 0.5,
        "strat_scale_medium": 0.75,
        "stage_gate_mode": "participant_valence",
        "stage_scale_nonpositive": 0.0,
        "stage_scale_low": 0.25,
        "stage_scale_medium": 0.6,
        "forward_adjacent_bonus_mode": "participant_valence",
        "forward_adjacent_min_valence": 0.5,
        "forward_adjacent_scale": 1.0,
        "dwell_decay_mode": "linear",
        "dwell_free_turns": 5,
        "dwell_decay_turns": 5,
    },
}


def available_reward_profiles() -> Tuple[str, ...]:
    return tuple(REWARD_PROFILE_OVERRIDES.keys())


def apply_reward_profile(
    stage_params: Dict[str, float | int | str],
    reward_profile: Optional[str] = None,
) -> Dict[str, float | int | str]:
    """
    Merge a named reward profile into an existing stage config.

    Defaults to `baseline`, which preserves the historical reward behavior.
    This makes experimental reward variants easy to toggle and easy to roll
    back without editing reward logic.
    """
    profile = str(reward_profile or BASE_REWARD_PROFILE).strip().lower()
    if profile not in REWARD_PROFILE_OVERRIDES:
        available = ", ".join(sorted(REWARD_PROFILE_OVERRIDES))
        raise ValueError(f"Unknown reward profile '{profile}'. Available: {available}")

    merged = dict(stage_params)
    merged.update(REWARD_PROFILE_OVERRIDES[profile])
    merged["reward_profile"] = profile
    return merged


# Stage-Appropriate Acts (Example - Needs Review/Refinement)
STAGE_APPROPRIATE_ACTS: Dict[GMIStage, List[FacilitatorAct]] = {
    GMIStage.ENGAGING: [
        FacilitatorAct.GREET_CLOSE,
        FacilitatorAct.REFLECTION,
        FacilitatorAct.ASK_INFO,
        FacilitatorAct.NORMALIZE_REASSURE,
        FacilitatorAct.EMPATHIC_REACT,
        FacilitatorAct.BACKCHANNEL,
    ],
    GMIStage.EXPLORING: [
        FacilitatorAct.REFLECTION,
        FacilitatorAct.ASK_INFO,
        FacilitatorAct.ASK_EMOTION,
        FacilitatorAct.INVITE_SHIFT,
        FacilitatorAct.EMPATHIC_REACT,
        FacilitatorAct.BACKCHANNEL,
    ],
    GMIStage.BROADENING: [
        FacilitatorAct.REFLECTION,
        FacilitatorAct.INVITE_SHIFT,
        FacilitatorAct.ACK_ENCOURAGE,
        FacilitatorAct.ASK_CONSENT,
        FacilitatorAct.EMPATHIC_REACT,
    ],
    GMIStage.MOVING_TO_ACTION: [
        FacilitatorAct.PLAN_WITH_PARTICIPANT,
        FacilitatorAct.GIVE_SOLUTION,
        FacilitatorAct.ASK_CONSENT,
        FacilitatorAct.ACK_ENCOURAGE,
        FacilitatorAct.REFLECTION,
        FacilitatorAct.GREET_CLOSE,
    ],
    # --- MODIFICATION ---
    # Based on your feedback, removed PLAN_WITH_PARTICIPANT.
    # Kept a minimal list for "finishing" the session.
    GMIStage.TERMINATION: [
        FacilitatorAct.GREET_CLOSE,  # For the "Close" part
        # FacilitatorAct.SUMMARIZE,  # To summarize progress
        FacilitatorAct.ACK_ENCOURAGE,  # To affirm changes
    ],
}


# --- Cohesion Dictionary Loading and Checking ---
def _load_seance_cohesion_dict(file_path: pathlib.Path) -> Dict[str, Set[str]]:
    """Loads cohesion-related example words from the SEANCE categ.csv file."""

    # FIX: Updated map based on the provided CSV snippet
    # !!! VERIFY / ADJUST THIS MAPPING BASED ON YOUR FULL CSV !!!
    category_map = {
        # LIWC Category : [ SEANCE Index / Variable Category Names (lowercase) ]
        "we": [
            "our_gi",
            "our_gi_nouns",
            "our_gi_verbs",
            "our_gi_adjectives",
            "our_gi_adverbs",
        ],  # Found in full_list snippet (e.g., Row 131, 728)
        "posemo": [
            "positive emotion words"
        ],  # Found in categ.csv "Variable Category" (Rows 27-39)
        "family": [
            "kin_2_gi",
            "family_liwc_nouns",
            "family_liwc_verbs",
            "family_liwc_adjectives",
            "affpt_lasswell_nouns",
        ],  # Found in categ.csv "Index" (e.g., Row 141, 530, 764)
        "friend": [
            "friends_liwc_nouns",
            "friends_liwc_verbs",
            "friends_liwc_adjectives",
            "feelinglove_galc",
        ],  # Found in categ.csv "Index" (e.g., Row 531, 30)
        "affiliation": [
            "social relations",
            "affil_gi",
            "affil_gi_nouns",
            "affil_gi_verbs",
            "affil_gi_adjectives",
            "socrel_gi",
            "powcoop_lasswell",
        ],  # Category (Row 40) + Index (Row 134, 139, 178)
    }

    # Create reverse map for lookup
    seance_to_liwc = {}
    for liwc_cat, seance_names in category_map.items():
        for name in seance_names:
            seance_to_liwc[name.lower()] = liwc_cat  # Use lowercase

    cohesion_words: Dict[str, Set[str]] = {cat: set() for cat in category_map.keys()}
    cohesion_stems: Dict[str, Set[str]] = {cat: set() for cat in category_map.keys()}

    # Try different encodings, starting with latin-1 (common for Excel exports)
    encodings_to_try = ["latin-1", "cp1252", "utf-8"]
    file_content = None

    if not file_path.exists():
        print(
            f"[SEANCE Load] WARNING: File not found at {file_path}; "
            "cohesion reward is disabled."
        )
        return {cat: set() for cat in category_map.keys()}

    for encoding in encodings_to_try:
        try:
            with open(file_path, "r", encoding=encoding) as csvfile:
                reader = csv.reader(csvfile)
                header = next(reader)  # Read header
                try:
                    # Find column indices dynamically
                    idx_index_col = header.index("Index")
                    idx_var_cat_col = header.index("Variable Category")
                    idx_examples_col = header.index("examples (not POS specific)")
                except ValueError as e:
                    print(f"[SEANCE Load] ERROR: Missing column: {e}. Header={header}")
                    continue  # Try next encoding if columns not found

                file_content = list(reader)  # Read all content if encoding works
                print(
                    f"[SEANCE Load] Successfully read file '{file_path.name}' with encoding: {encoding}"
                )
                break  # Stop trying encodings
        except UnicodeDecodeError:
            print(
                f"[SEANCE Load] INFO: Failed to decode with {encoding}, trying next..."
            )
            continue
        except Exception as e:
            print(f"[SEANCE Load] ERROR reading file headers/content: {e}.")
            continue

    if file_content is None:
        print(
            f"[SEANCE Load] ERROR: Could not decode or parse header from file with any tried encodings: {encodings_to_try}."
        )
        return {cat: set() for cat in category_map.keys()}

    # Process content read successfully
    try:
        for row in file_content:
            if not row or len(row) <= max(
                idx_index_col, idx_var_cat_col, idx_examples_col
            ):
                continue

            seance_index = row[idx_index_col].strip().lower()
            seance_var_cat = row[idx_var_cat_col].strip().lower()
            examples_str = row[idx_examples_col].strip().replace('"', "")

            target_liwc_cat = seance_to_liwc.get(seance_index) or seance_to_liwc.get(
                seance_var_cat
            )

            if target_liwc_cat:
                examples = [
                    ex.strip().lower() for ex in examples_str.split(",") if ex.strip()
                ]
                for ex in examples:
                    if ex.endswith("*"):
                        stem = ex[:-1]
                        if stem:
                            cohesion_stems[target_liwc_cat].add(stem)
                    elif ex:  # Add non-empty words
                        cohesion_words[target_liwc_cat].add(ex)

        # Fallback for "we" if missing/empty (Our_GI should be found though)
        if not cohesion_words.get("we") and not cohesion_stems.get("we"):
            print(
                "[SEANCE Load] WARNING: 'We' category missing/empty. Adding defaults."
            )
            cohesion_words["we"].update(
                {"we", "us", "our", "ours", "ourselves", "let's"}
            )

        print("[SEANCE Load] Loaded cohesion examples:")
        final_cohesion_dict = {}
        for cat in category_map.keys():
            final_set = cohesion_words[cat].copy()
            final_set.update(s + "*" for s in cohesion_stems[cat])
            final_cohesion_dict[cat] = final_set
            print(
                f"  - {cat}: {len(cohesion_words[cat])} words, {len(cohesion_stems[cat])} stems -> {len(final_set)} total entries"
            )

        return final_cohesion_dict

    except Exception as e:
        print(f"[SEANCE Load] ERROR processing SEANCE content: {e}.")
        return {cat: set() for cat in category_map.keys()}


# --- Load dictionary when the module is imported ---
try:
    _SCRIPT_DIR = pathlib.Path(__file__).parent.resolve()
    # FIX: Updated file path to data/seance/categ.csv
    _SEANCE_FILE_PATH = _SCRIPT_DIR.parent.parent.parent / "data/seance/categ.csv"
    COHESION_DICT_LOADED = _load_seance_cohesion_dict(_SEANCE_FILE_PATH)
    _PUNCTUATION_REMOVER = str.maketrans("", "", string.punctuation)
except Exception as e:
    print(f"[Reward Module] FATAL: Failed to initialize cohesion dictionary: {e}")
    COHESION_DICT_LOADED = None
    _PUNCTUATION_REMOVER = None


def _check_cohesion(text: str) -> float:
    """
    Calculates a soft cohesion score (0.0 to 1.0) based on weighted category matches.
    Replaces the previous binary 3-out-of-5 check.
    """
    # 1. Safety checks
    if not text or not COHESION_DICT_LOADED or not _PUNCTUATION_REMOVER:
        return 0.0

    # 2. Tokenization
    text_lower = text.lower().translate(_PUNCTUATION_REMOVER)
    words = text_lower.split()
    if not words:
        return 0.0

    word_set = set(words)  # For fast exact lookups

    # 3. Define Weights (Solution 1 configuration)
    # 'We' is the strongest signal of group formation (40% of the score).
    # Other categories contribute 20% each.
    weights = {
        "we": 0.35,
        "posemo": 0.16,
        "family": 0.16,
        "friend": 0.16,
        "affiliation": 0.17,
    }

    current_score = 0.0

    # 4. Check each category
    for category, word_list_with_stems in COHESION_DICT_LOADED.items():
        found_in_category = False

        # Check against the loaded dictionary for this category
        for entry in word_list_with_stems:
            if entry.endswith("*"):  # Stem matching
                stem = entry[:-1]
                if stem and any(word.startswith(stem) for word in words):
                    found_in_category = True
                    break
            elif entry in word_set:  # Exact word matching
                found_in_category = True
                break

        # 5. Accumulate score
        if found_in_category:
            # Default to 0.2 if category name doesn't match keys above
            current_score += weights.get(category, 0.2)

    return current_score


# --- End Cohesion ---


def _anneal_beta(stage_params: Dict[str, float], epoch: Optional[int]) -> float:
    """Linearly anneal strategic shaping toward a non-zero floor."""
    beta = float(stage_params.get("beta", 0.4))
    beta_floor = float(stage_params.get("beta_floor", 0.15))
    anneal_end_epoch = int(stage_params.get("beta_anneal_end_epoch", 20))

    if epoch is None or anneal_end_epoch <= 0:
        return beta
    if beta <= beta_floor:
        return beta

    clipped_epoch = max(0, min(int(epoch), anneal_end_epoch))
    progress = clipped_epoch / float(anneal_end_epoch)
    return beta + progress * (beta_floor - beta)


def _compute_repeat_penalty(
    facilitator_act_enum: FacilitatorAct,
    recent_facilitator_acts: Optional[List[str]],
    repeat_delta: float,
    repeat_penalty_mode: str = "linear",
    repeat_penalty_cap: float = 1.0,
) -> float:
    """
    Penalty for consecutive same-act streaks.

    The current act itself is counted. A single use is free; then penalties
    are applied according to `repeat_penalty_mode`.

    - linear:       -delta, -2*delta, -3*delta (capped)
    - exponential:  -delta, -2*delta, -4*delta, -8*delta, ... (capped)
    """
    if repeat_delta <= 0:
        return 0.0

    current_name = facilitator_act_enum.name
    streak = 1
    for act_name in reversed(recent_facilitator_acts or []):
        if act_name != current_name:
            break
        streak += 1

    if streak <= 1:
        return 0.0

    mode = str(repeat_penalty_mode or "linear").strip().lower()
    if mode == "exponential":
        raw_penalty = repeat_delta * (2 ** (streak - 2))
        if repeat_penalty_cap > 0:
            raw_penalty = min(raw_penalty, repeat_penalty_cap)
        return -raw_penalty

    raw_penalty = min(streak - 1, 3) * repeat_delta
    if repeat_penalty_cap > 0:
        raw_penalty = min(raw_penalty, repeat_penalty_cap)
    return -raw_penalty


def _stage_dwell_decay(
    stage_dwell_turns: int,
    stage_params: Dict[str, float],
) -> float:
    """
    Decay multiplier for r_strat when the agent stays in the same stage
    for too many turns. Returns a value in [0.0, 1.0].

    After `dwell_free_turns` in the same stage, the multiplier decays
    linearly to 0 over the next `dwell_decay_turns` turns.
    """
    dwell_mode = str(stage_params.get("dwell_decay_mode", "none")).strip().lower()
    if dwell_mode != "linear":
        return 1.0

    free = int(stage_params.get("dwell_free_turns", 5))
    decay_len = int(stage_params.get("dwell_decay_turns", 5))

    if stage_dwell_turns <= free:
        return 1.0
    if decay_len <= 0:
        return 0.0
    over = stage_dwell_turns - free
    return max(0.0, 1.0 - over / float(decay_len))


def _gate_positive_strat_reward(
    r_strat: float,
    participant_act_enum: Optional[ParticipantAct],
    stage_params: Dict[str, float],
) -> float:
    """
    Optional outcome-conditioned shaping.

    Research mode only: keep strategic shaping, but discount it when the
    observed participant act suggests low-quality or resistant progress.
    Defaults preserve the current reward exactly.
    """
    if r_strat <= 0:
        return r_strat

    gate_mode = str(stage_params.get("strat_gate_mode", "none")).strip().lower()
    if gate_mode != "participant_valence":
        return r_strat

    participant_valence = 0.0
    if participant_act_enum is not None:
        try:
            participant_valence = float(participant_act_to_valence(participant_act_enum))
        except Exception:
            participant_valence = 0.0

    scale_nonpositive = float(stage_params.get("strat_scale_nonpositive", 0.25))
    scale_low = float(stage_params.get("strat_scale_low", 0.5))
    scale_medium = float(stage_params.get("strat_scale_medium", 0.75))

    if participant_valence <= 0.0:
        return r_strat * scale_nonpositive
    if participant_valence < 0.25:
        return r_strat * scale_low
    if participant_valence < 0.5:
        return r_strat * scale_medium
    return r_strat


def _participant_valence(participant_act_enum: Optional[ParticipantAct]) -> float:
    if participant_act_enum is None:
        return 0.0
    try:
        return float(participant_act_to_valence(participant_act_enum))
    except Exception:
        return 0.0


def _gate_positive_stage_reward(
    r_stage: float,
    participant_act_enum: Optional[ParticipantAct],
    stage_params: Dict[str, float],
) -> float:
    """
    Optional outcome-conditioned transition shaping.

    Positive stage jumps should not earn full credit when the observed participant
    act is weak, resistant, or merely informational.
    """
    if r_stage <= 0:
        return r_stage

    gate_mode = str(stage_params.get("stage_gate_mode", "none")).strip().lower()
    if gate_mode != "participant_valence":
        return r_stage

    participant_valence = _participant_valence(participant_act_enum)
    scale_nonpositive = float(stage_params.get("stage_scale_nonpositive", 0.0))
    scale_low = float(stage_params.get("stage_scale_low", 0.25))
    scale_medium = float(stage_params.get("stage_scale_medium", 0.6))

    if participant_valence <= 0.0:
        return r_stage * scale_nonpositive
    if participant_valence < 0.25:
        return r_stage * scale_low
    if participant_valence < 0.5:
        return r_stage * scale_medium
    return r_stage


def _forward_adjacent_bonus(
    beta: float,
    participant_act_enum: Optional[ParticipantAct],
    stage_params: Dict[str, float],
) -> float:
    """
    Optional credit for next-stage actions when the participant response shows
    sufficiently strong progress. This keeps transitional action-building
    competitive without rewarding it unconditionally.
    """
    bonus_mode = (
        str(stage_params.get("forward_adjacent_bonus_mode", "none")).strip().lower()
    )
    if bonus_mode != "participant_valence":
        return 0.0

    participant_valence = _participant_valence(participant_act_enum)
    min_valence = float(stage_params.get("forward_adjacent_min_valence", 0.5))
    scale = float(stage_params.get("forward_adjacent_scale", 1.0))
    if participant_valence < min_valence:
        return 0.0
    return beta * scale


def _stage_sensitive_act_bonus(
    facilitator_act_enum: FacilitatorAct,
    stage_before_facilitator_action: int,
    stage_params: Dict[str, float],
) -> float:
    """
    Optional positive-only shaping for MI-consistent early-stage acts.

    This is intentionally small and stage-specific so we can encourage
    reflective exploration without modifying r_out or r_stage.
    """
    try:
        stage_name = GMIStage(stage_before_facilitator_action).name.lower()
    except ValueError:
        return 0.0

    if facilitator_act_enum == FacilitatorAct.REFLECTION:
        return float(stage_params.get(f"reflection_bonus_{stage_name}", 0.0))
    if facilitator_act_enum == FacilitatorAct.EMPATHIC_REACT:
        return float(stage_params.get(f"empathic_bonus_{stage_name}", 0.0))
    if facilitator_act_enum == FacilitatorAct.ASK_EMOTION:
        return float(stage_params.get(f"ask_emotion_bonus_{stage_name}", 0.0))
    return 0.0


def _scale_outcome_reward(
    r_out: float,
    participant_act_enum: Optional[ParticipantAct],
    stage_params: Dict[str, float],
) -> float:
    if participant_act_enum is None or r_out == 0.0:
        return r_out

    r_out *= float(stage_params.get("outcome_scale_default", 1.0))
    if participant_act_enum == ParticipantAct.CHANGE_FUTURE:
        r_out *= float(stage_params.get("outcome_scale_change_future", 1.0))
    elif participant_act_enum == ParticipantAct.NEW_PERSPECT:
        r_out *= float(stage_params.get("outcome_scale_new_perspect", 1.0))
    elif participant_act_enum == ParticipantAct.POS_FEELING:
        r_out *= float(stage_params.get("outcome_scale_pos_feeling", 1.0))
    return r_out


# --- Main Reward Calculation Function ---
def calculate_reward(
    participant_utterance: str,
    participant_act_enum: Optional[ParticipantAct],
    facilitator_act_enum: FacilitatorAct,
    current_stage_idx: int,
    previous_stage_idx: int,
    stage_before_facilitator_action: int,
    stage_params: Dict[str, float],
    cohesion_params: Dict[str, float],
    recent_facilitator_acts: Optional[List[str]] = None,
    epoch: Optional[int] = None,
    stage_dwell_turns: int = 0,
) -> Tuple[float, Dict[str, float]]:
    """Calculates the total reward."""

    # 1. Participant Outcome Reward (r_out)
    # Stage-gated: CHANGE_FUTURE gets discounted in early stages to prevent
    # premature commitment-language farming.
    r_out = 0.0
    if participant_act_enum:
        try:
            r_out = float(participant_act_to_valence(participant_act_enum))
        except ValueError:
            pass
        # Gate only CHANGE_FUTURE by pre-response committed stage
        if (
            participant_act_enum == ParticipantAct.CHANGE_FUTURE
            and r_out > 0
            and bool(stage_params.get("gate_change_future_by_stage", True))
        ):
            pre_stage = previous_stage_idx  # committed stage before participant response
            if pre_stage <= 0:  # ENGAGING: premature compliance
                r_out *= 0.25
            elif pre_stage <= 1:  # EXPLORING: emerging, partial credit
                r_out *= 0.5
            # BROADENING (2) or later: full credit, no discount
        r_out = _scale_outcome_reward(
            r_out=r_out,
            participant_act_enum=participant_act_enum,
            stage_params=stage_params,
        )

    # 2a. Stage Transition Reward (r_stage) - YOUR (+1/0/-1) LOGIC
    # This is the (potentially large) reward for advancing/regressing.
    r_stage = 0.0
    # Use 'alpha' from config for magnitude, default to 1.0 if not set
    alpha = stage_params.get("alpha", 1.0)
    stage_regression_scale = float(stage_params.get("stage_regression_scale", 1.0))
    if current_stage_idx > previous_stage_idx:
        r_stage = alpha * min(
            current_stage_idx, 3
        )  # Later stages worth more; cap at 3 (exclude TERMINATION)
    elif current_stage_idx < previous_stage_idx:
        r_stage = -alpha * min(previous_stage_idx, 3) * stage_regression_scale
    # If they are equal, r_stage remains 0.0
    r_stage = _gate_positive_stage_reward(
        r_stage=r_stage,
        participant_act_enum=participant_act_enum,
        stage_params=stage_params,
    )

    # 2b. Strategic Act Reward (r_strat) - Transition-aware leniency
    # +beta  if act is appropriate for the current stage
    #  0     if act is appropriate for an adjacent stage (forward-looking or lingering)
    # -beta  if act is inappropriate for any nearby stage
    r_strat = 0.0
    beta = _anneal_beta(stage_params, epoch)
    try:
        stage_idx = stage_before_facilitator_action
        current_stage_enum = GMIStage(stage_idx)
        current_appropriate = STAGE_APPROPRIATE_ACTS.get(current_stage_enum, [])

        if facilitator_act_enum in current_appropriate:
            r_strat = beta
        else:
            # Check adjacent stages (±1) for transition-aware leniency.
            backward_appropriate: set = set()
            forward_appropriate: set = set()
            for offset in (-1, 1):
                neighbor_idx = stage_idx + offset
                if 0 <= neighbor_idx < NUM_GMI_STAGES:
                    try:
                        neighbor_stage = GMIStage(neighbor_idx)
                        acts = set(STAGE_APPROPRIATE_ACTS.get(neighbor_stage, []))
                        if offset < 0:
                            backward_appropriate.update(acts)
                        else:
                            forward_appropriate.update(acts)
                    except ValueError:
                        pass
            if facilitator_act_enum in forward_appropriate:
                r_strat = _forward_adjacent_bonus(
                    beta=beta,
                    participant_act_enum=participant_act_enum,
                    stage_params=stage_params,
                )
            elif facilitator_act_enum in backward_appropriate:
                r_strat = 0.0  # neutral: lingering prior-stage act
            else:
                r_strat = -beta  # truly inappropriate
    except ValueError:
        pass  # Stage enum not found, no strategic reward

    r_strat += _stage_sensitive_act_bonus(
        facilitator_act_enum=facilitator_act_enum,
        stage_before_facilitator_action=stage_before_facilitator_action,
        stage_params=stage_params,
    )

    r_strat = _gate_positive_strat_reward(
        r_strat=r_strat,
        participant_act_enum=participant_act_enum,
        stage_params=stage_params,
    )

    # 2c. Stage dwell decay — reduce r_strat when camping in one stage
    if r_strat > 0:
        dwell_mult = _stage_dwell_decay(stage_dwell_turns, stage_params)
        r_strat *= dwell_mult

    # 3. Cohesion Reward (r_coh)
    r_coh = 0.0
    gamma_coh = cohesion_params.get("gamma_coh", 0.1)
    r_coh = gamma_coh * _check_cohesion(participant_utterance)

    # 3b. Facilitator act repetition penalty (r_repeat)
    r_repeat = _compute_repeat_penalty(
        facilitator_act_enum=facilitator_act_enum,
        recent_facilitator_acts=recent_facilitator_acts,
        repeat_delta=float(stage_params.get("repeat_delta", 0.05)),
        repeat_penalty_mode=str(stage_params.get("repeat_penalty_mode", "linear")),
        repeat_penalty_cap=float(stage_params.get("repeat_penalty_cap", 1.0)),
    )

    # 4. Combine Rewards — equal sum, no weights.
    # Relative importance is controlled by component magnitudes (alpha, beta, gamma_coh, valence values).
    total_reward = r_out + r_stage + r_strat + r_coh + r_repeat

    # Update reward_components to log all parts
    reward_components = {
        "r_out": r_out,
        "r_stage": r_stage,
        "r_coh": r_coh,
        "r_strat": r_strat,
        "r_repeat": r_repeat,
        "total": total_reward,
    }

    return total_reward, reward_components
