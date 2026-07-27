# src/gmit/env/group_env.py
from __future__ import annotations

import csv
import itertools
import os
import pathlib
import time
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import gymnasium as gym
import numpy as np
from gymnasium import spaces

try:
    from rich.console import Console
    from rich.panel import Panel
    from rich.rule import Rule
    from rich.text import Text

    _RICH_AVAILABLE = True
except Exception:
    Console = type(None)  # type: ignore
    Panel = type(None)  # type: ignore
    Text = type(None)  # type: ignore
    Rule = type(None)  # type: ignore
    _RICH_AVAILABLE = False

from gmit.agents.participant import Participant
from gmit.agents.taxonomy import (
    FACILITATOR_ACTS,
    ParticipantAct,
    ParticipantStyle,
    ParticipantType,
    FacilitatorAct,
)
from gmit.agents.facilitator_nlg import generate_facilitator_utterance
from gmit.utils.fewshot import load_participant_fewshot

from .reward import NUM_GMI_STAGES, GMIStage, calculate_reward
from .stage_estimator import StageTransitionSmoother, parse_stage_response


class GroupMIEnv(gym.Env):
    """Two simulated participants + a facilitator policy in a GMI session."""

    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        theme: str,
        horizon: int,
        seed: Optional[int],
        encoder,
        participant_A: Participant,
        participant_B: Participant,
        facilitator_llm,
        stage_llm,
        stage_reward_config: Dict,
        cohesion_reward_config: Dict,
        prompt_dir: Optional[str] = None,
        dump_dialog_csv: bool = False,
        da_csv_basename: str = "dialog_acts_test.csv",
        randomize_participants: bool = False,
        silent: bool = False,
        participant_style: str = ParticipantStyle.GMIT.value,
    ):
        super().__init__()
        self.theme = theme
        self.horizon = horizon
        self.rng = np.random.default_rng(seed if seed is not None else 0)

        # external components
        self.enc = encoder
        self.facilitator_llm = facilitator_llm
        self.stage_llm = stage_llm

        # actors
        self.A = participant_A
        self.B = participant_B
        self.randomize_participants = randomize_participants
        self.silent = silent
        self.participant_style = str(participant_style or ParticipantStyle.GMIT.value).strip().lower()

        # Round-Robin pairs
        self.all_participant_pairs = list(
            itertools.combinations_with_replacement(list(ParticipantType), 2)
        )
        self._pair_weights: Optional[Dict[tuple, float]] = None
        self._weighted_pairs: Optional[list] = None
        self._weighted_probs: Optional[np.ndarray] = None

        # prompts
        self.prompt_dir = pathlib.Path(prompt_dir) if prompt_dir else None

        # rolling history
        self.K = 15
        self.embed_dim = getattr(self.enc, "dim", 384)

        self.utts_A: deque[str] = deque([""] * self.K, maxlen=self.K)
        self.utts_B: deque[str] = deque([""] * self.K, maxlen=self.K)
        self.utts_T: deque[str] = deque([""] * self.K, maxlen=self.K)
        self.acts_A: deque[int] = deque([0] * self.K, maxlen=self.K)
        self.acts_B: deque[int] = deque([0] * self.K, maxlen=self.K)
        self.acts_T: deque[int] = deque([0] * self.K, maxlen=self.K)

        # observation/action space
        self.obs_dim = 3 * self.K + 3 * self.K * self.embed_dim + 1 + NUM_GMI_STAGES
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(self.obs_dim,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(len(FACILITATOR_ACTS))

        # reward/stage config
        self.stage_reward_cfg = stage_reward_config
        self.cohesion_reward_cfg = cohesion_reward_config
        self.stage_parse_max_attempts = int(
            self.stage_reward_cfg.get("parse_max_attempts", 1)
        )
        self.stage_parse_retry_sleep = float(
            self.stage_reward_cfg.get("parse_retry_sleep", 0.0)
        )
        # session state
        self._turn = 0
        self._internal_step = 0
        self._who_next = "A"
        self._current_stage_idx = 0
        self._previous_stage_idx = 0
        self._stage_dwell_turns = 0

        self._stage_smoother = StageTransitionSmoother(
            history_len=self.stage_reward_cfg.get("stage_history_len", 5),
            min_support=self.stage_reward_cfg.get("stage_min_support", 3),
            jump_min_support=self.stage_reward_cfg.get("stage_jump_min_support", 4),
            recent_support=self.stage_reward_cfg.get("stage_recent_support", 2),
            min_dwell_turns=self.stage_reward_cfg.get("stage_min_dwell_turns", 2),
            max_delta_per_commit=self.stage_reward_cfg.get(
                "stage_max_delta_per_commit", 1
            ),
            regress_extra_support=self.stage_reward_cfg.get(
                "stage_regress_extra_support", 1
            ),
            initial_stage_idx=self._current_stage_idx,
        )
        self.pending_stage = None

        self._done = False

        # rendering
        self.console = Console() if _RICH_AVAILABLE else None
        self._rendering_enabled = False

        # fixed opening
        self.FIXED_START_UTTERANCE = (
            "Welcome everyone. Let's begin by hearing what's on your mind."
        )
        self.FIXED_START_ACT = FacilitatorAct.GREET_CLOSE

        # few-shot examples
        self.participant_fewshot = load_participant_fewshot(self.participant_style)

        # dialog-act tracking
        self._episode_id = 0
        self._da_rows: List[Dict[str, object]] = []
        self._csv_path: Optional[pathlib.Path] = None
        self.da_dump_enabled: bool = bool(dump_dialog_csv)
        base_csv = (str(da_csv_basename) or "").strip()
        self.da_csv_basename: str = base_csv if base_csv else "dialog_acts_test.csv"
        self._epoch_idx: Optional[int] = None

    def set_allowed_pairs(self, pairs: list) -> None:
        """Update the participant pair pool for curriculum learning (hard gate mode)."""
        self.all_participant_pairs = pairs
        self._episode_id = 0  # Reset to avoid stale modular indices
        # Clear weighted sampling so reset() falls back to round-robin
        self._pair_weights = None
        self._weighted_pairs = None
        self._weighted_probs = None

    def set_pair_weights(self, weights: Dict[tuple, float]) -> None:
        """Set per-pair sampling weights for soft curriculum."""
        self._pair_weights = weights
        self._weighted_pairs = list(weights.keys())
        probs = np.array(list(weights.values()))
        self._weighted_probs = probs / probs.sum()

    def set_epoch_idx(self, epoch: Optional[int]) -> None:
        self._epoch_idx = int(epoch) if epoch is not None else None

    def config_da_dump(self, enabled: bool, basename: Optional[str] = None) -> None:
        self.da_dump_enabled = bool(enabled)
        if basename:
            self.da_csv_basename = str(basename)
        self._csv_path = None

    def start_da_csv_logging(self, full_path: str) -> None:
        """Sets an explicit full path for the dialogue acts CSV, bypassing _resolve_csv_path."""
        self._csv_path = Path(full_path)
        self.da_dump_enabled = True

    def _norm_act_idx(self, idx: int, is_facilitator: bool) -> float:
        n = len(FACILITATOR_ACTS) if is_facilitator else len(list(ParticipantAct))
        if n <= 1:
            return 0.0
        return float(idx) / float(n - 1)

    def _emb(self, text: str) -> np.ndarray:
        if not text:
            return np.zeros(self.embed_dim, dtype=np.float32)
        try:
            MAX_ENCODER_CHARS = 2048
            if len(text) > MAX_ENCODER_CHARS:
                text = text[:MAX_ENCODER_CHARS]
            emb = self.enc.encode([text])[0].astype(np.float32)
            if np.isnan(emb).any():
                print("[FacilitatorEnv] WARNING: NaN in embedding; zeroing.")
                return np.nan_to_num(emb, nan=0.0)
            return emb
        except Exception as e:
            print(f"[FacilitatorEnv] WARNING: Encoder error: {e}")
            return np.zeros(self.embed_dim, dtype=np.float32)

    def _one_hot_stage(self) -> np.ndarray:
        vec = np.zeros(NUM_GMI_STAGES, dtype=np.float32)
        if 0 <= self._current_stage_idx < NUM_GMI_STAGES:
            vec[self._current_stage_idx] = 1.0
        return vec

    def _obs(self) -> np.ndarray:
        actsA = np.array(
            [self._norm_act_idx(i, False) for i in self.acts_A], dtype=np.float32
        )
        actsB = np.array(
            [self._norm_act_idx(i, False) for i in self.acts_B], dtype=np.float32
        )
        actsT = np.array(
            [self._norm_act_idx(i, True) for i in self.acts_T], dtype=np.float32
        )
        embA = np.vstack([self._emb(u) for u in self.utts_A])
        embB = np.vstack([self._emb(u) for u in self.utts_B])
        embT = np.vstack([self._emb(u) for u in self.utts_T])
        turn_ptr = np.array(
            [(self._turn % self.horizon) / max(1, self.horizon - 1)], dtype=np.float32
        )
        stage_vec = self._one_hot_stage()

        parts = [
            actsA,
            actsB,
            actsT,
            embA.flatten(),
            embB.flatten(),
            embT.flatten(),
            turn_ptr,
            stage_vec,
        ]
        parts = [np.nan_to_num(p, nan=0.0) for p in parts]
        vec = np.concatenate(parts, axis=0)
        vec = np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)
        assert vec.shape[0] == self.obs_dim, (
            f"Obs dim {vec.shape[0]} != expected {self.obs_dim}"
        )
        return vec

    def _check_obs(self, obs):
        arr = np.asarray(obs, dtype=np.float32)
        assert np.isfinite(arr).all(), "non-finite obs"
        assert arr.shape == self.observation_space.shape, (
            f"obs shape {arr.shape} != {self.observation_space.shape}"
        )
        return obs

    def _estimate_gmi_stage(self, context: str) -> Tuple[int, Dict[str, object]]:
        """
        Estimates the current GMI stage using an LLM.
        Returns (committed_stage_idx, diagnostics_dict).
        Applies smoothing before committing stage changes so raw oscillations and
        large jumps do not immediately drive the committed stage.
        """
        prompt_template = (
            "Analyze the dialogue about {theme}. Current stage is {current_stage}. "
            "Respond with *only* the next GMI stage name.\n\n"
            "Allowed tokens: ENGAGING, EXPLORING, BROADENING, MOVING_TO_ACTION\n\n"
            "DIALOGUE:\n{history}\n\nCURRENT STAGE:"
        )
        if self.prompt_dir:
            try:
                p = self.prompt_dir / "gmi_stages" / "stage_classification_prompt.txt"
                if p.exists():
                    prompt_template = p.read_text(encoding="utf-8")
            except Exception as e:
                print(f"[FacilitatorEnv] WARNING: stage prompt read failed: {e}")

        current_stage_enum = GMIStage(self._current_stage_idx)
        base_prompt = prompt_template.format(
            current_stage=current_stage_enum.name,
            history=context,
            theme=self.theme,
            stage_names=", ".join([s.name for s in GMIStage]),
        )

        # --- 1. Get Candidate Prediction from LLM ---
        candidate_stage_idx = self._current_stage_idx  # default fallback

        for attempt in range(self.stage_parse_max_attempts):
            suffix = (
                ""
                if attempt == 0
                else "\n\nIMPORTANT:\nReply with EXACTLY ONE of: ENGAGING | EXPLORING | BROADENING | MOVING_TO_ACTION\n"
                if attempt == 1
                else '\n\nREPLY IN JSON ONLY (NO EXTRA TEXT): {"current_stage":"ENGAGING|EXPLORING|BROADENING|MOVING_TO_ACTION"}\n'
            )
            prompt = base_prompt + suffix
            msgs = [{"role": "user", "content": prompt}]
            temperature = 0.0  # deterministic: retries tighten format, not resample

            try:
                resp = self.stage_llm.chat(msgs, temperature=temperature)
                val = parse_stage_response(resp)
                if val is not None:
                    candidate_stage_idx = val
                    break  # Success

                if attempt + 1 < self.stage_parse_max_attempts:
                    if self.stage_parse_retry_sleep > 0:
                        time.sleep(self.stage_parse_retry_sleep)
                    continue
            except Exception:
                if attempt + 1 < self.stage_parse_max_attempts:
                    if self.stage_parse_retry_sleep > 0:
                        time.sleep(self.stage_parse_retry_sleep)
                    continue

        # --- 2. Smooth raw prediction before committing it ---
        return self._update_stage_from_raw_candidate(candidate_stage_idx)

    def _update_stage_from_raw_candidate(
        self, candidate_stage_idx: int
    ) -> Tuple[int, Dict[str, object]]:
        self._stage_smoother.current_stage_idx = self._current_stage_idx
        self._stage_smoother.pending_stage = self.pending_stage
        committed_stage_idx, diag = self._stage_smoother.observe(candidate_stage_idx)
        self._current_stage_idx = committed_stage_idx
        self.pending_stage = self._stage_smoother.pending_stage
        return committed_stage_idx, diag

    def _render_turn(
        self,
        speaker_name: str,
        category: str,
        text: str,
        turn_idx: int,
        is_facilitator: bool = False,
    ):
        if self.silent or not self.console:
            return
        color = (
            "cyan"
            if is_facilitator
            else ("magenta" if speaker_name == "Participant A" else "green")
        )
        title_turn = f"[Turn {turn_idx + 1}/{self.horizon}] "
        stage_info = (
            f" [Stage: {GMIStage(self._current_stage_idx).name}]"
            if turn_idx >= 0
            else ""
        )
        participant_type_info = ""
        if not is_facilitator:
            p_type = (
                self.A.participant_type
                if speaker_name == "Participant A"
                else self.B.participant_type
            )
            participant_type_info = f" [Type: {p_type.name}]"
        title = Text.assemble(
            (title_turn, "bold dim grey50"),
            (speaker_name, f"bold {color}"),
            (stage_info, "dim orange3"),
            (participant_type_info, "dim yellow"),
        )
        body = Text.assemble(
            (text or "", "white"),
            (f"  [Act: {category}]", "dim grey70"),
        )
        panel = Panel(
            body, title=title, border_style="grey42", expand=False
        )
        self.console.print(panel)

    def _resolve_csv_path(self) -> Path:
        base_env = os.environ.get("DA_OUT_DIR")
        if base_env:
            base = Path(base_env).resolve()
        else:
            repo_root = Path(__file__).resolve().parents[3]
            base = repo_root / "data" / "da_tracts"

        date_dir = os.environ.get("DA_DATE_DIR", datetime.now().strftime("%Y-%m-%d"))
        out_dir = base / date_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        return out_dir / self.da_csv_basename

    def _dump_da_rows_if_enabled(self) -> None:
        if not self.da_dump_enabled or not self._da_rows:
            return
        if self._csv_path is None:
            self._csv_path = self._resolve_csv_path()
        write_header = not self._csv_path.exists()
        try:
            with open(self._csv_path, "a", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                if write_header:
                    w.writerow(
                        [
                            "epoch",
                            "episode",
                            "turn",
                            "speaker",
                            "act",
                            "text",
                            "stage_before",
                            "stage_after",
                            "raw_stage",
                            "committed_stage",
                            "pending_stage",
                            "stage_dist",
                            "participant_a_type",
                            "participant_b_type",
                        ]
                    )
                for r in self._da_rows:
                    w.writerow(
                        [
                            r.get("epoch", self._epoch_idx),
                            r["episode"],
                            r["turn"],
                            r["speaker"],
                            r["act"],
                            r.get("text", ""),
                            r["stage_before"],
                            r["stage_after"],
                            r.get("raw_stage", ""),
                            r.get("committed_stage", ""),
                            r.get("pending_stage", ""),
                            r.get("stage_dist", ""),
                            r["participant_a_type"],
                            r["participant_b_type"],
                        ]
                    )
            print(f"[FacilitatorEnv] Dialog-acts CSV appended -> {self._csv_path}")
        except Exception as e:
            print(f"[FacilitatorEnv] ERROR: writing {self.da_csv_basename} failed: {e}")

    def reset(self, *, seed: Optional[int] = None, options: Optional[Dict] = None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self._turn = 0
        self._internal_step = 0
        self._who_next = "A"
        self._done = False
        self._rendering_enabled = False

        self.pending_stage = None
        self._current_stage_idx = 0
        self._previous_stage_idx = 0
        self._stage_dwell_turns = 0
        self._stage_smoother.reset(self._current_stage_idx)

        # Pair selection: weighted sampling (soft curriculum) or round-robin (hard/off)
        if self.randomize_participants:
            if self._pair_weights is not None:
                idx = self.rng.choice(len(self._weighted_pairs), p=self._weighted_probs)
                pA_type, pB_type = self._weighted_pairs[idx]
            else:
                pair_index = self._episode_id % len(self.all_participant_pairs)
                pA_type, pB_type = self.all_participant_pairs[pair_index]
            self.A.participant_type = pA_type
            self.B.participant_type = pB_type

        # Reset participant readiness and recent-text history for new episode
        self.A.reset_readiness()
        self.B.reset_readiness()

        env_epoch = os.environ.get("GMIT_CURRENT_TEST_EPOCH")
        if env_epoch is not None:
            try:
                self._epoch_idx = int(env_epoch)
            except ValueError:
                pass

        self.context: List[str] = []
        self.utts_A.clear()
        self.utts_A.extend([""] * self.K)
        self.utts_B.clear()
        self.utts_B.extend([""] * self.K)
        self.utts_T.clear()
        self.utts_T.extend([""] * self.K)
        self.acts_A.clear()
        self.acts_A.extend([0] * self.K)
        self.acts_B.clear()
        self.acts_B.extend([0] * self.K)
        self.acts_T.clear()
        self.acts_T.extend([0] * self.K)

        self._episode_id += 1
        self._da_rows = []

        start_text = self.FIXED_START_UTTERANCE
        start_act_idx = FACILITATOR_ACTS.index(self.FIXED_START_ACT)
        self.utts_T.append(start_text)
        self.acts_T.append(start_act_idx)
        self.context.append(
            f"Facilitator ({self.FIXED_START_ACT.full_name}): {start_text}"
        )

        self._current_stage_idx, _ = self._estimate_gmi_stage("The session is starting.")
        # Do not let the synthetic opening turn seed future transitions.
        self._stage_smoother.reset(self._current_stage_idx)
        self.pending_stage = None
        self._previous_stage_idx = self._current_stage_idx

        self._da_rows.append(
            {
                "epoch": self._epoch_idx,
                "episode": self._episode_id,
                "turn": 0,
                "speaker": "Facilitator",
                "act": self.FIXED_START_ACT.name,
                "text": start_text,
                "stage_before": GMIStage(self._current_stage_idx).name,
                "stage_after": GMIStage(self._current_stage_idx).name,
                "participant_a_type": self.A.participant_type.name,
                "participant_b_type": self.B.participant_type.name,
            }
        )

        initial_info = {
            "participant_A_type": self.A.participant_type.name,
            "participant_B_type": self.B.participant_type.name,
            "stage": GMIStage(self._current_stage_idx).name,
        }

        if not self.silent and self.console and _RICH_AVAILABLE:
            p_info = f"Participant A: {self.A.participant_type.name} | Participant B: {self.B.participant_type.name}"
            self.console.print(
                Panel(p_info, title="Participant Types", style="dim", border_style="dim")
            )

        obs = self._obs()
        obs = np.nan_to_num(obs, nan=0.0, posinf=0.0, neginf=0.0)
        self._check_obs(obs)
        return obs, initial_info

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        if isinstance(self.action_space, spaces.Discrete):
            action = int(action)
        assert self.action_space.contains(action), f"invalid action: {action}"

        if self._done:
            return self._obs(), 0.0, True, False, {}

        facilitator_action_taken = int(np.clip(action, 0, len(FACILITATOR_ACTS) - 1))
        facilitator_act_enum = FACILITATOR_ACTS[facilitator_action_taken]
        stage_before_facilitator_action = self._current_stage_idx

        if self._turn == 0 and self._internal_step == 0:
            facilitator_act_enum = self.FIXED_START_ACT
            facilitator_action_taken = FACILITATOR_ACTS.index(facilitator_act_enum)
            facilitator_text = self.FIXED_START_UTTERANCE
        else:
            try:
                full_context = "\n".join(self.context[-10:])
                # Build a list of the last 3 facilitator act names for the coherence hint
                prev_acts = (
                    [FACILITATOR_ACTS[i].full_name for i in list(self.acts_T)[-3:]]
                    if self.acts_T
                    else []
                )
                facilitator_text = generate_facilitator_utterance(
                    llm=self.facilitator_llm,
                    act=facilitator_act_enum,
                    context=full_context,
                    prompt_dir=self.prompt_dir,
                    theme=self.theme,
                    prev_acts=prev_acts,
                )
            except Exception as e:
                facilitator_text = "[NLG function call failed]"
                print(f"[FacilitatorEnv] Facilitator NLG Error: {e}")

        self.context.append(
            f"Facilitator ({facilitator_act_enum.full_name}): {facilitator_text}"
        )
        self._render_turn(
            "Facilitator",
            facilitator_act_enum.full_name,
            facilitator_text,
            self._turn,
            is_facilitator=True,
        )
        self.utts_T.append(facilitator_text)
        self.acts_T.append(facilitator_action_taken)

        self._da_rows.append(
            {
                "epoch": self._epoch_idx,
                "episode": self._episode_id,
                "turn": int(self._turn),
                "speaker": "Facilitator",
                "act": facilitator_act_enum.name,
                "text": facilitator_text,
                "stage_before": GMIStage(stage_before_facilitator_action).name,
                "stage_after": GMIStage(self._current_stage_idx).name,
                "participant_a_type": self.A.participant_type.name,
                "participant_b_type": self.B.participant_type.name,
            }
        )

        who = self._who_next
        participant = self.A if who == "A" else self.B
        participant_name = "Participant A" if who == "A" else "Participant B"
        full_ctx = "\n".join(self.context[-30:])

        # Build recent facilitator-act history from actual dialogue rows, not padded deques.
        recent_t_rows = [r for r in self._da_rows if r["speaker"] == "Facilitator"]
        recent_t_act_names = [r["act"] for r in recent_t_rows]
        recent_t_acts = []
        for act_name in recent_t_act_names:
            try:
                recent_t_acts.append(FacilitatorAct[act_name].full_name)
            except Exception:
                recent_t_acts.append(act_name)

        if recent_t_acts:
            participant.update_readiness(
                recent_t_acts[-1], recent_facilitator_acts=recent_t_acts[-10:]
            )

        participant_act_enum: Optional[ParticipantAct] = None
        p_text = "[LLM call failed]"
        try:
            out = participant.next(
                context=full_ctx,
                n_turn=self._turn,
                total_turns=self.horizon,
                theme=self.theme,
                fewshot_pairs=self.participant_fewshot,
                recent_facilitator_acts=recent_t_acts[-10:],
            )
            p_cat, p_text = out.get("category", "UNSPECIFIED"), out.get("text", "")
            current_line = f"{participant_name} ({p_cat}): {p_text}"
            self.context.append(current_line)
            utts_deque = self.utts_A if who == "A" else self.utts_B
            acts_deque = self.acts_A if who == "A" else self.acts_B
            utts_deque.append(p_text)
            try:
                participant_act_enum = ParticipantAct(p_cat)
                idx = list(ParticipantAct).index(participant_act_enum)
            except Exception:
                idx = 0
            acts_deque.append(idx)
            self._render_turn(participant_name, p_cat, p_text, self._turn)
        except Exception as e:
            print(f"[FacilitatorEnv] Participant {who} LLM Error: {e}")
            self.context.append(f"{participant_name} (ERROR): [LLM call failed]")
            utts_deque = self.utts_A if who == "A" else self.utts_B
            acts_deque = self.acts_A if who == "A" else self.acts_B
            utts_deque.append("[LLM call failed]")
            acts_deque.append(0)
            self._render_turn(participant_name, "ERROR", "[LLM call failed]", self._turn)

        self._previous_stage_idx = self._current_stage_idx
        stage_context = "\n".join(self.context[-30:])
        self._current_stage_idx, stage_diag = self._estimate_gmi_stage(stage_context)

        # Track how many consecutive turns the agent stays in the same stage
        if self._current_stage_idx == self._previous_stage_idx:
            self._stage_dwell_turns += 1
        else:
            self._stage_dwell_turns = 0

        self._da_rows.append(
            {
                "epoch": self._epoch_idx,
                "episode": self._episode_id,
                "turn": int(self._turn),
                "speaker": participant_name,
                "act": (participant_act_enum.name if participant_act_enum else "UNSPECIFIED"),
                "text": p_text,
                "stage_before": GMIStage(self._previous_stage_idx).name,
                "stage_after": GMIStage(self._current_stage_idx).name,
                "raw_stage": stage_diag.get("raw_stage"),
                "committed_stage": stage_diag.get("committed_stage"),
                "pending_stage": stage_diag.get("pending_stage"),
                "stage_dist": stage_diag.get("dist"),
                "participant_a_type": self.A.participant_type.name,
                "participant_b_type": self.B.participant_type.name,
            }
        )

        total_reward, reward_components = calculate_reward(
            participant_utterance=p_text,
            participant_act_enum=participant_act_enum,
            facilitator_act_enum=facilitator_act_enum,
            current_stage_idx=self._current_stage_idx,
            previous_stage_idx=self._previous_stage_idx,
            stage_before_facilitator_action=stage_before_facilitator_action,
            stage_params=self.stage_reward_cfg,
            cohesion_params=self.cohesion_reward_cfg,
            recent_facilitator_acts=recent_t_act_names[-11:-1],
            epoch=self._epoch_idx,
            stage_dwell_turns=self._stage_dwell_turns,
        )
        safe_reward_components = {
            k: (0.0 if isinstance(v, (float, int)) and not np.isfinite(v) else v)
            for k, v in reward_components.items()
        }

        self._turn += 1
        self._internal_step = 0
        self._who_next = "B" if who == "A" else "A"
        done = self._turn >= self.horizon or (
            self._current_stage_idx == NUM_GMI_STAGES - 1
        )
        self._done = done

        try:
            obs = self._obs()
        except AssertionError as e:
            print(f"[FacilitatorEnv] CRITICAL: observation build failed: {e}")
            shape = self.observation_space.shape
            if shape is not None:
                obs = np.zeros(shape, dtype=np.float32)
            else:
                raise e
            done = True
            self._done = True
            total_reward = -10.0

        info = {
            "stage": GMIStage(self._current_stage_idx).name,
            "participant_A_type": self.A.participant_type.name,
            "participant_B_type": self.B.participant_type.name,
            **safe_reward_components,
        }

        if done:
            info["final_trajectory"] = " -> ".join(
                [
                    f"{r['speaker']}: {r['act']}"
                    for r in self._da_rows
                    if r["turn"] != 0 or r["speaker"] == "Facilitator"
                ]
            )
            info["dialog_act_rows"] = list(self._da_rows)
            self._dump_da_rows_if_enabled()

            if self.console and self._rendering_enabled:
                title = f"[bold] Episode finished after {self._turn} turns. [/bold]"
                if Rule:
                    self.console.rule(title, style="dim grey50")
                else:
                    print(f"\n--- {title} ---")
                self._rendering_enabled = False

        obs = np.nan_to_num(obs, nan=0.0, posinf=0.0, neginf=0.0)
        if not np.isfinite(total_reward):
            total_reward = 0.0

        reward = float(total_reward)
        assert np.isfinite(reward), "non-finite reward"
        assert isinstance(done, (bool, np.bool_)), "terminated must be bool"
        self._check_obs(obs)
        return obs, reward, done, False, info

    def render(self):
        if not self.console:
            print("[FacilitatorEnv] Rich library not available.")
            return
        rule_title = f"[bold yellow] STARTING RENDERED EPISODE (Turn {self._turn + 1}/{self.horizon}) [/bold yellow]"
        if Rule:
            self.console.rule(rule_title, style="yellow")
        else:
            print(f"\n--- {rule_title} ---")
        self._rendering_enabled = True
        if _RICH_AVAILABLE:
            p_info = f"Participant A: {self.A.participant_type.name} | Participant B: {self.B.participant_type.name}"
            self.console.print(
                Panel(
                    p_info, title="Participant Types", style="yellow", border_style="yellow"
                )
            )

    def close(self):
        if self.console:
            self.console.print("[FacilitatorEnv] Closing environment.", style="dim")
        else:
            print("[FacilitatorEnv] Closing environment.")
