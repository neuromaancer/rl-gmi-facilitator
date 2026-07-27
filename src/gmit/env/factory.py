# src/gmit/env/factory.py
"""
Environment factory helpers.

Provides:
  - build_participants_and_encoder()  — creates Participant agents + SentenceEncoder
  - make_env_instance()           — full GroupMIEnv factory (picklable for SubprocVecEnv)
"""
from __future__ import annotations

import os
import random
from typing import Optional

from gmit.agents.participant import Participant
from gmit.agents.taxonomy import ParticipantStyle, ParticipantType
from gmit.env.group_env import GroupMIEnv
from gmit.env.reward import BASE_REWARD_PROFILE, apply_reward_profile
from gmit.utils.encoders import SentenceEncoder
from gmit.utils.llm_router import LLMRouter


def _resolve_key(preferred_env: str, role_label: str) -> str:
    """Return API key from a preferred env-var, falling back to MISTRAL_API_KEY."""
    val = (os.getenv(preferred_env, "") or "").strip()
    if val:
        return val
    common = (os.getenv("MISTRAL_API_KEY", "") or "").strip()
    if common:
        print(f"[WARN] {preferred_env} not set; falling back to MISTRAL_API_KEY.")
        return common
    return ""


def build_participants_and_encoder(
    theme: str,
    total_turns: int,
    llm_provider: str,
    llm_model: str,
    llm_base_url: Optional[str],
    participant_style: str = ParticipantStyle.GMIT.value,
    encoder_model: str = "sentence-transformers/all-mpnet-base-v2",
    use_readiness: bool = False,
    open_persona_version: str = "v1",
):
    """Build Participant A, Participant B, and a SentenceEncoder."""
    enc = SentenceEncoder(model_name=encoder_model, device="cpu")

    keyA, keyB = None, None
    if llm_provider == "mistral":
        keyA = _resolve_key("PARTICIPANT_A_API_KEY", "Participant A")
        keyB = _resolve_key("PARTICIPANT_B_API_KEY", "Participant B")

    llmA = LLMRouter(provider=llm_provider, model=llm_model, api_key=keyA, base_url=llm_base_url)
    llmB = LLMRouter(provider=llm_provider, model=llm_model, api_key=keyB, base_url=llm_base_url)

    style = ParticipantStyle((participant_style or ParticipantStyle.GMIT.value).strip().lower())
    A = Participant(
        name="Participant A",
        participant_type=ParticipantType.OPEN,
        llm=llmA,
        style=style,
        use_readiness=use_readiness,
        open_persona_version=open_persona_version,
    )
    B = Participant(
        name="Participant B",
        participant_type=ParticipantType.RECEPTIVE,
        llm=llmB,
        style=style,
        use_readiness=use_readiness,
        open_persona_version=open_persona_version,
    )
    return A, B, enc


def make_env_instance(
    theme: str,
    turns: int,
    seed: int,
    llm_provider: str,
    llm_model_participants: str,
    llm_model_facilitator: str,
    llm_model_stage: str,
    llm_base_url: Optional[str],
    participant_style: str = ParticipantStyle.GMIT.value,
    dump_csv: bool = False,
    csv_name: str = "",
    silent: bool = False,
    encoder_model: str = "sentence-transformers/all-mpnet-base-v2",
    reward_profile: str = BASE_REWARD_PROFILE,
    stage_alpha: Optional[float] = None,
    use_readiness: bool = False,
    open_persona_version: str = "v1",
):
    """
    Standalone factory — safe to pickle for SubprocVectorEnv.
    Creates a fully-configured GroupMIEnv.
    """
    A, B, enc = build_participants_and_encoder(
        theme=theme,
        total_turns=turns,
        llm_provider=llm_provider,
        llm_model=llm_model_participants,
        llm_base_url=llm_base_url,
        participant_style=participant_style,
        encoder_model=encoder_model,
        use_readiness=use_readiness,
        open_persona_version=open_persona_version,
    )

    facilitator_key, stage_key = None, None
    if llm_provider == "mistral":
        facilitator_key = _resolve_key("FACILITATOR_API_KEY", "Facilitator")
        stage_key = _resolve_key("STAGE_API_KEY", "Stage Estimator")

    llm_facilitator = LLMRouter(
        provider=llm_provider, model=llm_model_facilitator, api_key=facilitator_key, base_url=llm_base_url
    )
    llm_stage = LLMRouter(
        provider=llm_provider, model=llm_model_stage, api_key=stage_key, base_url=llm_base_url
    )

    proc_seed = seed + random.randint(0, 10000)
    random_offset = random.randint(0, 50)

    stage_reward_config = apply_reward_profile(
        {
            "alpha": 1.0,
            "beta": 0.4,
            "beta_floor": 0.15,
            "beta_anneal_end_epoch": 20,
            "repeat_delta": 0.05,
            "stage_history_len": 5,
            "stage_min_support": 3,
            "stage_jump_min_support": 4,
            "stage_recent_support": 2,
            "stage_min_dwell_turns": 2,
            "stage_max_delta_per_commit": 1,
            "stage_regress_extra_support": 1,
        },
        reward_profile=reward_profile,
    )
    if stage_alpha is not None:
        stage_reward_config["alpha"] = float(stage_alpha)

    env = GroupMIEnv(
        theme=theme,
        horizon=turns,
        seed=proc_seed,
        encoder=enc,
        participant_A=A,
        participant_B=B,
        facilitator_llm=llm_facilitator,
        stage_llm=llm_stage,
        stage_reward_config=stage_reward_config,
        cohesion_reward_config={"gamma_coh": 1.0},
        dump_dialog_csv=dump_csv,
        da_csv_basename=csv_name,
        randomize_participants=True,
        silent=silent,
        participant_style=participant_style,
    )
    env._episode_id += random_offset
    return env
