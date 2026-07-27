# src/gmit/agents/taxonomy.py
from __future__ import annotations

import re
from enum import Enum
from typing import Dict, List, Optional

# ===================== Participant Types (used by LLM prompt) =====================


class ParticipantType(str, Enum):
    OPEN = "Open-to-Change"
    RESISTANT = "Resistant-to-Change"
    RECEPTIVE = "Receptive"  # aka Hesitant / evolves during the session


class ParticipantStyle(str, Enum):
    GMIT = "gmit"
    DREAM = "dream"


# ===================== Participant dialogue acts (labels coming from LLM) =====================


class ParticipantAct(str, Enum):
    # Basic MI Acts
    PERSONAL_INFO = "Sharing personal information or Describe past event"
    CHANGE_FUTURE = "Changing unhealthy behavior in the future"
    SUSTAIN_FUTURE = "Sustaining unhealthy behavior in the future"
    NEG_FEELING = "Sharing negative feeling or emotion"
    POS_FEELING = "Sharing positive feeling or emotion"
    NEW_PERSPECT = "Understanding or New Perspective"
    GREET_CLOSE = "Greeting or Closing"
    BACKCHANNEL = "Backchannel"
    ASK_MED_INFO = "Asking for Medical Information"

    # Added Social/Collaborative Acts (from Facilitator space)
    PARTICIPANT_NORMALIZE = "Experience Normalization and Reassurance"
    PARTICIPANT_ENCOURAGE = "Progress Acknowledgment and Encouragement"
    PARTICIPANT_EMPATHY = "Empathic Reaction"


PARTICIPANT_ACTS: List[ParticipantAct] = list(ParticipantAct)

PARTICIPANT_INTENT_DEFS: Dict[ParticipantAct, str] = {
    # Basic MI
    ParticipantAct.PERSONAL_INFO: "Describes past events or shares personal/medical info.",
    ParticipantAct.CHANGE_FUTURE: (
        "Expresses a CONCRETE intention to change an unhealthy behavior. "
        "To qualify, the utterance MUST contain: (1) a specific action (not just 'I'll try'), "
        "(2) an implicit or explicit timeframe or context trigger, "
        "(3) acknowledgment that it will be difficult OR a personal reason that makes it meaningful. "
        "Hollow tokens like 'I'll give that a try', 'yeah I'll do that', 'let's do this' "
        "do NOT qualify — use POS_FEELING or NEW_PERSPECT instead."
    ),
    ParticipantAct.SUSTAIN_FUTURE: "Defends the status quo or intention to keep an unhealthy behavior.",
    ParticipantAct.NEG_FEELING: "States a negative emotion or distress.",
    ParticipantAct.POS_FEELING: "States a positive emotion or relief.",
    ParticipantAct.NEW_PERSPECT: "Shows new understanding or a perspective shift.",
    ParticipantAct.GREET_CLOSE: "Greets or closes the interaction.",
    ParticipantAct.BACKCHANNEL: "Brief acknowledgments (e.g., 'yeah', 'mm-hm').",
    ParticipantAct.ASK_MED_INFO: "Asks for medical/support-related information.",
    # Added Social/Collaborative
    ParticipantAct.PARTICIPANT_NORMALIZE: "Normalizes another's experience; reassures by commonality.",
    ParticipantAct.PARTICIPANT_ENCOURAGE: "Recognizes another's progress/effort and encourages them.",
    ParticipantAct.PARTICIPANT_EMPATHY: "Expresses empathy explicitly toward another.",
}


def normalize_participant_category(raw: str) -> ParticipantAct:
    """
    Map noisy/free-form category strings to a canonical ParticipantAct.
    Tolerates case, punctuation, and minor wording differences.
    """
    if not raw:
        return ParticipantAct.PERSONAL_INFO

    # Exact match
    for act in ParticipantAct:
        if raw == act.value:
            return act

    x = raw.lower().strip()
    x = re.sub(r"[\*\_\-\~\`\"\']+", "", x)  # strip emphasis/fences
    x = re.sub(r"\s+", " ", x)

    if "change" in x and ("future" in x or "unhealthy" in x or "quit" in x):
        return ParticipantAct.CHANGE_FUTURE
    if any(w in x for w in ["sustain", "keep", "continue", "status quo"]):
        return ParticipantAct.SUSTAIN_FUTURE
    if any(w in x for w in ["negative", "anxiet", "sad", "frustrat", "dread", "angry"]):
        return ParticipantAct.NEG_FEELING
    if any(w in x for w in ["positive", "relief", "better", "hopeful", "glad"]):
        return ParticipantAct.POS_FEELING
    if any(
        w in x
        for w in ["understanding", "new perspective", "i see", "learned", "makes sense"]
    ):
        return ParticipantAct.NEW_PERSPECT

    # Check for new social acts
    if any(
        w in x
        for w in ["normalize", "reassure", "same for me", "i feel that too", "common"]
    ):
        return ParticipantAct.PARTICIPANT_NORMALIZE
    if any(
        w in x
        for w in [
            "encourage",
            "good job",
            "you can do it",
            "great point",
            "acknowledge",
        ]
    ):
        return ParticipantAct.PARTICIPANT_ENCOURAGE
    if any(
        w in x
        for w in [
            "empathy",
            "that sounds hard",
            "i understand",
            "sorry to hear",
            "empathic",
        ]
    ):
        return ParticipantAct.PARTICIPANT_EMPATHY

    if "greet" in x or "closing" in x or x in {"hi", "hello", "bye", "goodbye"}:
        return ParticipantAct.GREET_CLOSE
    if "backchannel" in x or x in {"mm", "hmm", "yeah", "uh", "um", "ok", "okay"}:
        return ParticipantAct.BACKCHANNEL
    if any(w in x for w in ["medical", "explain", "what does", "info", "information"]):
        return ParticipantAct.ASK_MED_INFO
    if "personal" in x or "describe past" in x or "past event" in x:
        return ParticipantAct.PERSONAL_INFO

    # last-resort fuzzy contains of canonical labels
    for act in ParticipantAct:
        if act.value.lower() in x:
            return act
    return ParticipantAct.PERSONAL_INFO


def participant_act_to_valence(act: ParticipantAct) -> float:
    """
    Graded reward mapping for MI participant dialogue acts.
    Positive values indicate behavior-change progress; negative indicate resistance.
    """
    _VALENCE_MAP = {
        ParticipantAct.CHANGE_FUTURE: +1.0,
        ParticipantAct.NEW_PERSPECT: +0.5,
        ParticipantAct.POS_FEELING: +0.25,
        ParticipantAct.PARTICIPANT_ENCOURAGE: +0.25,
        ParticipantAct.PARTICIPANT_NORMALIZE: +0.15,
        ParticipantAct.PARTICIPANT_EMPATHY: +0.15,
        ParticipantAct.PERSONAL_INFO: +0.1,
        ParticipantAct.BACKCHANNEL: 0.0,
        ParticipantAct.GREET_CLOSE: 0.0,
        ParticipantAct.ASK_MED_INFO: 0.0,
        ParticipantAct.NEG_FEELING: -0.1,
        ParticipantAct.SUSTAIN_FUTURE: -1.0,
    }
    return _VALENCE_MAP.get(act, 0.0)


# ===================== Facilitator dialogue acts (your discrete action set) =====================


class FacilitatorAct(Enum):
    """
    Enum for facilitator dialogue acts.
    The value is a tuple: (full_name, short_name_for_file, description)
    """

    # Enum Member          = (full_name, file_code, description)
    REFLECTION = (
        "Reflection",
        "r",
        "Conveys understanding without judging, interpreting, or advising.",
    )
    ASK_INFO = (
        "Ask for Information",
        "qi",
        "Seeks further details about events/statements/background.",
    )
    INVITE_SHIFT = (
        "Invite to Shift Outlook",
        "qper",
        "Offers a fresh outlook or invites imagining alternatives.",
    )
    ASK_EMOTION = (
        "Ask about current Emotions",
        "qe",
        "Asks to identify/rate current emotions.",
    )
    GIVE_SOLUTION = (
        "Give Solution",
        "ps",
        "Provides direct, concrete suggestions.",
    )
    PLAN_WITH_PARTICIPANT = (
        "Planning with the Participant",
        "p",
        "Co-creates a specific action plan.",
    )
    NORMALIZE_REASSURE = (
        "Experience Normalization and Reassurance",
        "n",
        "Normalizes experience; reassures by commonality.",
    )
    EDUCATE_GUIDE = (
        "Medical Education and Guidance",
        "gt",
        "Provides psychological/medical information.",
    )
    GREET_CLOSE = (
        "Greeting or Closing",
        "g",
        "Opens or closes politely.",
    )
    BACKCHANNEL = (
        "Backchannel",
        "ack",
        "Brief acknowledgments (e.g., 'mm-hm').",
    )
    ASK_CONSENT = (
        "ask for consent or validation",
        "qp",
        "Requests permission/validation before proceeding.",
    )
    ACK_ENCOURAGE = (
        "Progress Acknowledgment and Encouragement",
        "pr",
        "Recognizes progress/effort and encourages.",
    )
    EMPATHIC_REACT = (
        "Empathic Reaction",
        "emp",
        "Expresses empathy explicitly.",
    )
    NO_ACT = (
        "NoAct",
        "no_act",
        "Facilitator intentionally stays silent; participants speak to each other.",
    )

    @property
    def full_name(self) -> str:
        """The full, human-readable name (e.g., 'Reflection')"""
        return self.value[0]

    @property
    def short_name(self) -> Optional[str]:
        """The short code for filenames (e.g., 'r')"""
        return self.value[1]

    @property
    def description(self) -> str:
        """The prompt description (e.g., 'Conveys understanding...')"""
        return self.value[2]

    def __str__(self) -> str:
        """Makes str(FacilitatorAct.REFLECTION) return 'Reflection'"""
        return self.full_name


FACILITATOR_ACTS: List[FacilitatorAct] = list(FacilitatorAct)
