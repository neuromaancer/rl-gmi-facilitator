from __future__ import annotations

import re
from collections import deque
from typing import Dict, Optional, Tuple

import numpy as np

from .reward import GMIStage

_ALLOWED_STAGE_PATTERN = (
    r"(ENGAGING|EXPLORING|BROADENING|MOVING_TO_ACTION|TERMINATION)"
)


def parse_stage_response(text: str) -> Optional[int]:
    t = (text or "").strip().upper()
    if not t:
        return None

    t = re.sub(r"```(?:JSON|TEXT)?", "", t)
    t = re.sub(r"\s+", " ", t).strip()

    label_patterns = [
        r"CURRENT\s*STAGE\s*:?\s*" + _ALLOWED_STAGE_PATTERN + r"\b",
        r"NEXT\s*STAGE\s*:?\s*" + _ALLOWED_STAGE_PATTERN + r"\b",
        r"\bSTAGE\s*:?\s*" + _ALLOWED_STAGE_PATTERN + r"\b",
        r'"CURRENT_STAGE"\s*:\s*"' + _ALLOWED_STAGE_PATTERN + r'"',
        r'"STAGE"\s*:\s*"' + _ALLOWED_STAGE_PATTERN + r'"',
    ]
    for pattern in label_patterns:
        match = re.search(pattern, t)
        if match:
            return GMIStage[match.group(1)].value

    exact = re.fullmatch(_ALLOWED_STAGE_PATTERN, t)
    if exact:
        return GMIStage[exact.group(1)].value

    hits = [m.group(1) for m in re.finditer(r"\b" + _ALLOWED_STAGE_PATTERN + r"\b", t)]
    unique_hits = list(dict.fromkeys(hits))
    if len(unique_hits) == 1:
        return GMIStage[unique_hits[0]].value
    return None


class StageTransitionSmoother:
    def __init__(
        self,
        *,
        history_len: int = 5,
        min_support: int = 3,
        jump_min_support: int = 4,
        recent_support: int = 2,
        min_dwell_turns: int = 2,
        max_delta_per_commit: int = 1,
        regress_extra_support: int = 1,
        initial_stage_idx: int = GMIStage.ENGAGING.value,
    ) -> None:
        self.history_len = max(3, int(history_len))
        self.min_support = max(2, int(min_support))
        self.jump_min_support = max(self.min_support, int(jump_min_support))
        self.recent_support = max(1, int(recent_support))
        self.min_dwell_turns = max(0, int(min_dwell_turns))
        self.max_delta_per_commit = max(1, int(max_delta_per_commit))
        self.regress_extra_support = max(0, int(regress_extra_support))

        self.current_stage_idx = int(initial_stage_idx)
        self.pending_stage: Optional[int] = None
        self._raw_stage_history: deque[int] = deque(maxlen=self.history_len)
        self.turns_in_current_stage = 0

    def reset(self, stage_idx: int = GMIStage.ENGAGING.value) -> None:
        self.current_stage_idx = int(stage_idx)
        self.pending_stage = None
        self._raw_stage_history.clear()
        self.turns_in_current_stage = 0

    def _project_support_stage(
        self, candidate_stage_idx: int, current_stage_idx: int
    ) -> int:
        delta = candidate_stage_idx - current_stage_idx
        if delta == 0:
            return candidate_stage_idx
        step = int(np.sign(delta)) * min(abs(delta), self.max_delta_per_commit)
        return current_stage_idx + step

    def _count_support(
        self, history: list[int], support_stage_idx: int, current_stage_idx: int
    ) -> int:
        if support_stage_idx > current_stage_idx:
            return sum(1 for stage_idx in history if stage_idx >= support_stage_idx)
        return sum(1 for stage_idx in history if stage_idx <= support_stage_idx)

    def observe(self, candidate_stage_idx: int) -> Tuple[int, Dict[str, object]]:
        current_stage_idx = self.current_stage_idx
        raw_dist = abs(candidate_stage_idx - current_stage_idx)
        support_stage_idx = self._project_support_stage(
            candidate_stage_idx, current_stage_idx
        )
        self._raw_stage_history.append(candidate_stage_idx)

        history = list(self._raw_stage_history)
        support_count = self._count_support(history, support_stage_idx, current_stage_idx)
        recent_window = min(self.recent_support, len(history))
        recent_slice = history[-recent_window:]
        recent_count = self._count_support(
            recent_slice, support_stage_idx, current_stage_idx
        )
        dwell_turns = self.turns_in_current_stage

        diag: Dict[str, object] = {
            "raw_stage": GMIStage(candidate_stage_idx).name,
            "support_stage": GMIStage(support_stage_idx).name,
            "committed_stage": GMIStage(current_stage_idx).name,
            "pending_stage": None,
            "dist": raw_dist,
            "support_count": support_count,
            "recent_count": recent_count,
            "dwell_turns": dwell_turns,
            "support_threshold": None,
            "decision": None,
            "projected": support_stage_idx != candidate_stage_idx,
            "direction": (
                "forward"
                if candidate_stage_idx > current_stage_idx
                else "backward" if candidate_stage_idx < current_stage_idx else "stay"
            ),
        }

        if candidate_stage_idx == current_stage_idx:
            self.pending_stage = None
            self.turns_in_current_stage += 1
            diag["dwell_turns"] = self.turns_in_current_stage
            diag["decision"] = "stay_current"
            return current_stage_idx, diag

        recent_supported = recent_count >= recent_window
        support_threshold = (
            self.jump_min_support
            if candidate_stage_idx != support_stage_idx
            else self.min_support
        )
        if support_stage_idx < current_stage_idx:
            support_threshold += self.regress_extra_support
        enough_support = support_count >= support_threshold
        enough_dwell = dwell_turns >= self.min_dwell_turns
        diag["support_threshold"] = support_threshold

        if enough_support and recent_supported and enough_dwell:
            committed_stage_idx = support_stage_idx
            self.pending_stage = None
            self.turns_in_current_stage = 1
            self.current_stage_idx = committed_stage_idx
            diag["committed_stage"] = GMIStage(committed_stage_idx).name
            diag["target_stage"] = GMIStage(candidate_stage_idx).name
            diag["dwell_turns"] = self.turns_in_current_stage
            diag["decision"] = "commit_stepwise"
            return committed_stage_idx, diag

        self.pending_stage = support_stage_idx
        self.turns_in_current_stage += 1
        diag["pending_stage"] = GMIStage(support_stage_idx).name
        diag["dwell_turns"] = self.turns_in_current_stage
        diag["decision"] = "hold_pending"
        return current_stage_idx, diag
