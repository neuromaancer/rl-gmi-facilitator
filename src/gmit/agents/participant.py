# src/gmit/agents/participant.py
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Optional

from gmit.agents.taxonomy import (
    PARTICIPANT_INTENT_DEFS,
    ParticipantAct,
    ParticipantStyle,
    ParticipantType,
    normalize_participant_category,
)
from gmit.utils.json_utils import extract_first_json_obj, read_category_and_text
from gmit.utils.llm_router import LLMRouter
from gmit.utils.text import too_similar


MAX_PARTICIPANT_WORDS = 28

_READINESS_DEFAULTS: Dict[ParticipantType, float] = {
    ParticipantType.OPEN: 0.65,
    ParticipantType.RESISTANT: 0.20,
    ParticipantType.RECEPTIVE: 0.40,
}

_READINESS_INCREASES = {
    "Reflection",
    "Empathic Reaction",
    "Experience Normalization and Reassurance",
    "Progress Acknowledgment and Encouragement",
    "Planning with the Participant",
}
_READINESS_DECREASES = {"Give Solution", "Invite to Shift Outlook"}
_REACTANCE_STREAK_ACTS = {
    "Reflection",
    "Invite to Shift Outlook",
    "Give Solution",
    "Empathic Reaction",
    "Ask for Information",
    "Progress Acknowledgment and Encouragement",
    "Planning with the Participant",
}


def _trailing_streak(recent_facilitator_acts: Optional[List[str]], act_name: str) -> int:
    """Count the length of the current trailing streak for a facilitator act."""
    if not recent_facilitator_acts:
        return 0

    streak = 0
    for act in reversed(recent_facilitator_acts):
        if act != act_name:
            break
        streak += 1
    return streak


def _reactance_streak_act(recent_facilitator_acts: Optional[List[str]]) -> Optional[str]:
    """Return the repeated act name when a reactance-triggering streak is present."""
    if not recent_facilitator_acts or len(recent_facilitator_acts) < 3:
        return None

    last3 = recent_facilitator_acts[-3:]
    if len(set(last3)) != 1:
        return None

    repeated_act = last3[0]
    if repeated_act in _REACTANCE_STREAK_ACTS:
        return repeated_act
    return None


def _trim_to_word_limit(text: str, max_words: int = MAX_PARTICIPANT_WORDS) -> str:
    text = str(text or "").strip()
    words = text.split()
    if len(words) <= max_words:
        return text
    return " ".join(words[:max_words]).rstrip(",;:")


def _resolve_participant_acts(allowed_acts: Optional[List[str]]) -> List[ParticipantAct]:
    """Resolve configured participant act strings into canonical taxonomy values."""
    if not allowed_acts:
        return list(ParticipantAct)

    resolved: List[ParticipantAct] = []
    for act in allowed_acts:
        if isinstance(act, ParticipantAct):
            resolved.append(act)
            continue
        try:
            resolved.append(ParticipantAct(act))
        except Exception:
            resolved.append(normalize_participant_category(str(act)))
    return resolved


def _format_participant_catalog(acts: List[ParticipantAct]) -> str:
    lines = []
    for act in acts:
        definition = PARTICIPANT_INTENT_DEFS.get(act, "")
        lines.append(f"- {act.value}: {definition}")
    return "\n".join(lines)


def _format_dream_catalog(acts: List[ParticipantAct]) -> str:
    """Render DREAM-style category bullets, extended with the 3 group acts."""
    dream_defs = {
        ParticipantAct.PERSONAL_INFO: (
            "The participant describes a past event (could describe a past unhealthy behavior) "
            "or give some personal or medical information."
        ),
        ParticipantAct.CHANGE_FUTURE: (
            "The participant talks about the future and shows an intention or action taken "
            "towards actively changing one of his behavior in the future."
        ),
        ParticipantAct.SUSTAIN_FUTURE: (
            "The participant talks about the future and shows an intention or action taken "
            "towards actively sustaining one of his behavior in the future or denying one "
            "of his behavior."
        ),
        ParticipantAct.NEG_FEELING: (
            "The participant describes a negative feeling he has, or the participant describes and "
            "explicitly acknowledge a specific negative emotion he is feeling."
        ),
        ParticipantAct.POS_FEELING: (
            "The participant describes a positive feeling he has, or the participant describes and "
            "explicitly acknowledge a specific positive emotion he is feeling."
        ),
        ParticipantAct.NEW_PERSPECT: (
            "The participant expresses that he learned or understood something about himself "
            "or about his situation or the participant take a new perspective on the situation"
        ),
        ParticipantAct.GREET_CLOSE: (
            "The participant initiates or concludes the conversation with a greeting or closing statement."
        ),
        ParticipantAct.BACKCHANNEL: (
            "The participant acknowledges that they've heard the facilitator's words by interjecting "
            "with a brief response or acknowledgment or repeating exactly what the facilitator said."
        ),
        ParticipantAct.ASK_MED_INFO: (
            "The participant asks for the facilitator for medical or support-related information"
        ),
        ParticipantAct.PARTICIPANT_NORMALIZE: (
            "The participant normalizes another participant's experience or reassures them by saying "
            "that their struggle is understandable or shared."
        ),
        ParticipantAct.PARTICIPANT_ENCOURAGE: (
            "The participant acknowledges another participant's effort or progress and offers encouragement."
        ),
        ParticipantAct.PARTICIPANT_EMPATHY: (
            "The participant explicitly expresses empathy or compassion toward another participant's "
            "feelings or situation."
        ),
    }
    return "\n".join(f"- {act.value}: {dream_defs[act]}" for act in acts)


def _dream_theme_prefix(theme: Optional[str]) -> str:
    if theme:
        return f"You are here to talk about the behavior-change topic: {theme}.\n"
    return "You are here to talk about diet change and eating habits.\n"


def _group_coherence_prompt(theme: Optional[str], strong: bool = False) -> str:
    topic = (theme or "the session topic").strip() or "the session topic"
    prompt = (
        "## Group Coherence and Mutual Support\n"
        f"Participant A and Participant B must discuss the same behavior-change topic: {topic}.\n"
        "They must have similar, compatible, or shared goals. Do NOT introduce an unrelated goal or a separate problem.\n"
        "If the other participant has spoken, respond to their last statement before adding your own experience: "
        "acknowledge their difficulty, relate to it, encourage them, or build on their idea.\n"
        "Share similar experiences and suggest strategies that could help both participants when natural.\n"
        "Avoid two independent monologues. The dialogue should show mutual support and topic coherence between Participant A and Participant B.\n"
    )
    if strong:
        prompt += (
            "## Strong Shared Objective Mode\n"
            f"Participant A and Participant B share the same concrete behavior-change objective: {topic}.\n"
            "You may have different barriers, but do not create a separate objective for yourself.\n"
            "If you are Participant B and Participant A has spoken anywhere in the recent context, your first sentence MUST explicitly connect to one concrete detail from Participant A before adding your own experience.\n"
            "Do not start with a completely new barrier until you have acknowledged Participant A's concrete situation.\n"
            "Then add a comparison, encouragement, or one practical idea that could help both participants work toward the shared objective.\n"
            "Address the facilitator and the group; do not only speak to Participant A, and do not ignore Participant A.\n"
        )
    return prompt


@dataclass
class Participant:
    name: str  # e.g., "Participant A"
    participant_type: ParticipantType  # e.g., ParticipantType.OPEN
    llm: LLMRouter
    style: ParticipantStyle = ParticipantStyle.GMIT
    allowed_acts: Optional[List[str]] = None
    readiness_score: float = 0.5  # initialized properly in __post_init__
    use_readiness: bool = False  # When False, skip readiness/reactance prompt injection
    open_persona_version: str = "v1"
    group_coherence_enabled: bool = True
    strong_group_coherence_enabled: bool = False

    def __post_init__(self):
        self._recent_texts: List[str] = []
        self.readiness_score = _READINESS_DEFAULTS.get(self.participant_type, 0.45)
        self.open_persona_version = (self.open_persona_version or "v1").strip().lower()
        if self.open_persona_version not in {"v1", "v2"}:
            raise ValueError(
                f"Unsupported open_persona_version={self.open_persona_version!r}; expected 'v1' or 'v2'."
            )

    def update_readiness(
        self,
        facilitator_act_name: str,
        recent_facilitator_acts: Optional[List[str]] = None,
    ) -> None:
        """Adjust readiness based on the facilitator act that just occurred."""
        if not self.use_readiness:
            return
        if self.style == ParticipantStyle.DREAM:
            return

        current_streak = _trailing_streak(recent_facilitator_acts, facilitator_act_name)

        # Helpful acts can improve readiness, but repeated use quickly feels circular.
        if facilitator_act_name in _REACTANCE_STREAK_ACTS and current_streak >= 3:
            delta = -0.06
        elif facilitator_act_name in _REACTANCE_STREAK_ACTS and current_streak == 2:
            delta = 0.0
        elif facilitator_act_name in _READINESS_INCREASES:
            delta = +0.06
        elif facilitator_act_name in _READINESS_DECREASES:
            delta = -0.04
        else:
            delta = 0.0
        self.readiness_score = max(0.0, min(1.0, self.readiness_score + delta))

    def reset_readiness(self) -> None:
        """Reset readiness and recent text history (call at episode start)."""
        self.readiness_score = _READINESS_DEFAULTS.get(self.participant_type, 0.45)
        self._recent_texts.clear()

    def _gmit_participant_persona(
        self,
        participant_type: ParticipantType,
        n_turn: int = 0,
        total_turns: int = 10,
    ) -> str:
        """
        Returns a nuanced persona string.
        """
        base_instruction = (
            "You are a realistic GMI participant. Do NOT just repeat your stance on change. "
            "Share your feelings, personal stories, and struggles. "
            "Be conversational, not robotic."
        )

        if participant_type == ParticipantType.OPEN:
            if self.open_persona_version == "v2":
                return (
                    f"{base_instruction}\n"
                    "**Your Personality:** You are 'Open to Change'. You are willing to change your "
                    "behavior or way of thinking, and you are open to new ideas or suggestions. "
                    "Change still takes effort, so stay realistic, but do NOT default to resistance. "
                    "If a suggestion seems practical or personally meaningful, you may build on it rather "
                    "than immediately pushing it away. "
                    "**Key Behavior:** You can express NEW_PERSPECT and tentative CHANGE_FUTURE earlier "
                    "than other participant types. Small, concrete next steps are appropriate even before full "
                    "confidence, as long as they sound plausible for you."
                )
            return (
                f"{base_instruction}\n"
                "**Your Personality:** You are 'Open to Change' but change is genuinely hard for you. "
                "You want to quit (or change) but carry specific fears: "
                "stress without your coping habit, social pressure from friends, fear of failing again. "
                "You do NOT immediately agree to commit. You process advice critically — "
                "if you hear a suggestion, you first ask yourself 'can I actually do that?' "
                "before expressing any intention. "
                "**Key Behavior:** Feeling hopeful (POS_FEELING) is NOT the same as being committed. "
                "Express ambivalence or a personal barrier before — and often instead of — any CHANGE_FUTURE. "
                "CHANGE_FUTURE is only appropriate after you have voiced a specific, realistic plan "
                "(what, when, how) that feels personally meaningful to you."
            )

        if participant_type == ParticipantType.RESISTANT:
            return (
                f"{base_instruction}\n"
                "**Your Personality:** You are 'Resistant to Change' but NOT hostile without cause. "
                "You value your autonomy and hate being told what to do. You believe your behavior helps you cope with stress. "
                "You feel annoyed when pushed, but you might open up if the facilitator validates your feelings. "
                "**Key Behavior:** Defend your choices (Sustain Talk), but also explain WHY (Personal Info) and express annoyance (Negative Feeling) if pushed."
            )

        if participant_type == ParticipantType.RECEPTIVE:
            progress = n_turn / max(1, total_turns)
            if progress < 0.33:
                state = "Skeptical and hesitant. You are not sure if you belong here."
            elif progress < 0.66:
                state = "Curious but conflicted. You see the pros and cons of changing (Ambivalence)."
            else:
                state = "Cautiously optimistic. You are willing to try small steps."

            return (
                f"{base_instruction}\n"
                f"**Your Personality:** You are 'Receptive' (evolving). Current State: {state} "
                "You fluctuate between wanting to change and staying the same. "
                "**Key Behavior:** Ask questions, express doubt, and slowly warm up to the group."
            )

        return "You are a participant in a GMI session."

    def _dream_type_definition(
        self, participant_type: ParticipantType, n_turn: int, total_turns: int
    ) -> str:
        del total_turns  # DREAM used a fixed turn threshold in the type-conditioning path.
        if participant_type == ParticipantType.RESISTANT:
            return (
                "You are a participant resistant to change. You are not willing to change "
                "your behavior or your way of thinking. You are not open to new ideas "
                "or suggestions."
            )
        if participant_type == ParticipantType.OPEN:
            return (
                "You are a participant open to change. You are willing to change your "
                "behavior or your way of thinking. You are open to new ideas or suggestions. "
            )
        if participant_type == ParticipantType.RECEPTIVE:
            type_def = (
                "You are a participant receptive to change. You change your mind during "
                "the conversation. "
            )
            if int(n_turn) >= 20:
                return (
                    type_def
                    + "This is the end of the conversation. You are now more open to "
                    "change. You are willing to change your behavior or your way of "
                    "thinking. You are open to new ideas or suggestions."
                )
            return (
                type_def
                + "This is the beginning of the conversation. You are resistant to "
                "change. You are not willing to change your behavior or your way of "
                "thinking. You are not open to new ideas or suggestions."
            )
        return "You are a participant in a GMI session."

    def _build_messages_gmit(
        self,
        context: str,
        n_turn: int,
        total_turns: int,
        theme: Optional[str],
        fewshot_pairs: Optional[List[Dict[str, str]]] = None,
        recent_facilitator_acts: Optional[List[str]] = None,
    ) -> List[Dict[str, str]]:
        persona = self._gmit_participant_persona(self.participant_type, n_turn, total_turns)

        readiness_note = ""
        reactance_signal = ""

        if self.use_readiness:
            r = int(self.readiness_score * 10)
            if r < 7:
                readiness_note = (
                    f"\n**Your current readiness to commit: {r}/10.** "
                    "You are NOT yet ready for a firm commitment. "
                    "Express ambivalence, personal barriers, or fears first.\n"
                )
            elif r < 9:
                readiness_note = (
                    f"\n**Your current readiness: {r}/10.** "
                    "You are cautiously warming up. A specific commitment is possible "
                    "only if you can name exactly what you will do and why it matters.\n"
                )
            else:
                readiness_note = (
                    f"\n**Your current readiness: {r}/10.** "
                    "You feel genuinely ready. A concrete CHANGE_FUTURE is appropriate "
                    "if it names a specific action, not just agreement.\n"
                )

            repeated_act = _reactance_streak_act(recent_facilitator_acts)
            if repeated_act:
                if repeated_act == "Reflection":
                    reactance_signal = (
                        "\n**REACTANCE:** The facilitator has used 'Reflection' 3 times in a row. "
                        "Real participants can start to feel stuck, mirrored, or like the conversation is not moving. "
                        "Lean toward skepticism, frustration, or clarifying what is still missing. "
                        "Do NOT become more cooperative just because the facilitator keeps reflecting.\n"
                    )
                else:
                    reactance_signal = (
                        f"\n**REACTANCE:** The facilitator has repeated '{repeated_act}' 3 times in a row. "
                        "Real participants feel talked-at when this happens. "
                        "Lean toward NEG_FEELING, SUSTAIN_FUTURE, or skepticism. "
                        "Do NOT respond positively to repetitive reframing or advice.\n"
                    )

        style_rules = (
            "## STRICT OUTPUT RULES ##\n"
            "1.  **SINGLE UTTERANCE:** You MUST respond with only ONE utterance.\n"
            f"2.  **LENGTH:** Keep it low-pressure: 1 short sentence preferred, 2 short sentences only if needed, {MAX_PARTICIPANT_WORDS} words MAXIMUM.\n"
            "3.  **STYLE:** The dialogue is spoken. Use natural phrasing, minor hesitations (… or —), or optional tags [sighs].\n"
            "4.  **FORMAT:** You MUST return a SINGLE, valid JSON object. Do NOT write any text or thoughts before or after the JSON. Your entire response MUST be the JSON object and nothing else."
        )

        repetition_rule = ""
        if self._recent_texts:
            last_k = self._recent_texts[-3:]
            joined = "; ".join(last_k)
            repetition_rule = (
                "\n5.  **REPETITION:** Do NOT repeat or paraphrase any of these recent phrases: "
                f"{joined}. Produce fresh wording and content."
            )

        acts = _resolve_participant_acts(self.allowed_acts)
        catalog = "\n".join(
            f'- "{act.value}": {PARTICIPANT_INTENT_DEFS.get(act, "")}' for act in acts
        )

        coherence_prompt = (
            _group_coherence_prompt(theme, self.strong_group_coherence_enabled)
            if self.group_coherence_enabled
            else ""
        )

        system = (
            f"You are {self.name}, a participant in a small group motivational interviewing GMI session.\n"
            f"The group consists *only* of: Facilitator, Participant A, and Participant B.\n"
            f"You MUST ONLY speak as {self.name}. Do NOT invent or speak for other participants (e.g., Participant C, Participant D, etc.).\n\n"
            f"## Your Persona:\n{persona}\n"
            f"{readiness_note}"
            f"{reactance_signal}\n"
            f"## Session Theme:\n{theme or 'General well-being'}\n"
            f"{coherence_prompt}\n"
            f"Turn {n_turn + 1} of {total_turns}.\n\n"
            f"## Allowed Acts (You MUST choose one category from this list):\n{catalog}\n\n"
            f"{style_rules}"
            f"{repetition_rule}\n"
        )

        if fewshot_pairs:
            k = len(fewshot_pairs)
            ex_lines: List[str] = []
            for i in range(k):
                pair = fewshot_pairs[i]
                if isinstance(pair, dict):
                    ip = str(pair.get("input", "")).strip()
                    op = str(pair.get("output", "")).strip()
                elif isinstance(pair, (list, tuple)) and len(pair) >= 2:
                    ip = str(pair[0]).strip()
                    op = str(pair[1]).strip()
                else:
                    continue
                if ip and op:
                    ex_lines.append(
                        f"Example {i + 1} Input:\n{ip}\nExample {i + 1} Output:\n{op}"
                    )
            if ex_lines:
                system += "\nFew-shot formatting cues:\n" + "\n\n".join(ex_lines)

        user = (
            f"<<< Context : {context}\n"
            'Generate the participant\'s next utterance. YOU MUST RESPOND WITH ONLY A SINGLE JSON OBJECT like: {"Category": [category], "Participant\'s Utterance": [utterance]} >>>'
        )

        return [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]

    def _build_messages_dream(
        self,
        context: str,
        n_turn: int,
        total_turns: int,
        theme: Optional[str],
        fewshot_pairs: Optional[List[Dict[str, str]]] = None,
        recent_facilitator_acts: Optional[List[str]] = None,
    ) -> List[Dict[str, str]]:
        del recent_facilitator_acts  # DREAM baseline does not condition on facilitator streaks.

        type_def = self._dream_type_definition(self.participant_type, n_turn, total_turns)
        acts = _resolve_participant_acts(self.allowed_acts)
        catalog = _format_dream_catalog(acts)
        coherence_prompt = (
            _group_coherence_prompt(theme, self.strong_group_coherence_enabled)
            if self.group_coherence_enabled
            else ""
        )

        system = f""" You are a participant talking with a facilitator. Your task is to generate the participant's next utterance and respect the intent given from one of the following predefined categories:
{catalog}
You are of one of the following type, this type gives your personality:
- Resistant to change : You are not willing to change your behavior or your way of thinking. You are not open to new ideas or suggestions and are really difficult to convince.
- Open to change : You are willing to change your behavior or your way of thinking. You are open to new ideas or suggestions. You are easy to convince.
-Hesitant : You are a participant receptive to change, you change you mind during the conversation. You are in need to take a new perspective to change your mind.
 The dialogue is happening orally, use a oral style language with hesitation, repetition, and deviation.
You will only respond with one participant's utterance. Do not provide explanations or notes. Make only one proposition. Keep it low-pressure: 1 short sentence preferred, 2 short sentences only if needed, {MAX_PARTICIPANT_WORDS} words maximum. Use [laughter] to signal a participant laughter, [laughs] to signal a participant laugh, [sighs] to signal a participant sigh, [gasps] to signal a participant gasps, [clears throat] to signal a participant clears throat, — or ... for hesitation, and CAPITALIZATION for emphasis of a word. If the facilitator does not respect basic dialog rules like greeting at the beginning of the conversation or answering questions then add [WRONG] at the beginning of your utterance.
This is a small group session with only Facilitator, Participant A, and Participant B. You are {self.name} and must only speak as {self.name}. If the facilitator explicitly leaves space, you may respond to the other participant's last utterance.
{coherence_prompt}
You MUST return a SINGLE valid JSON object and nothing else.
"""

        msgs: List[Dict[str, str]] = [{"role": "system", "content": system}]

        if fewshot_pairs:
            for pair in fewshot_pairs:
                if isinstance(pair, dict):
                    ip = str(pair.get("input", "")).strip()
                    op = str(pair.get("output", "")).strip()
                elif isinstance(pair, (list, tuple)) and len(pair) >= 2:
                    ip = str(pair[0]).strip()
                    op = str(pair[1]).strip()
                else:
                    continue
                if ip and op:
                    msgs.append({"role": "user", "content": ip})
                    msgs.append({"role": "assistant", "content": op})

        theme_prefix = _dream_theme_prefix(theme)
        user = (
            theme_prefix
            + f"""
    Type : {type_def} This is your starting personality but you can change your mind if the facilitator builds a good relationship with you and is convincing enough.
    <<< Context : {context}
    Generate the participant 's next utterance and its category in the form {{"Category": [category], "Participant's Utterance": [utterance]}}
    The context represent the full state of the dialogue.
    If the facilitator does not respect basic dialogue rules such as beginning with a greeting or answering questions then add the tag [WRONG] at the begining of the participant utterance.
>>>"""
        )
        msgs.append({"role": "user", "content": user})
        return msgs

    def _build_messages(
        self,
        context: str,
        n_turn: int,
        total_turns: int,
        theme: Optional[str],
        fewshot_pairs: Optional[List[Dict[str, str]]] = None,
        recent_facilitator_acts: Optional[List[str]] = None,
    ) -> List[Dict[str, str]]:
        if self.style == ParticipantStyle.DREAM:
            return self._build_messages_dream(
                context,
                n_turn,
                total_turns,
                theme,
                fewshot_pairs,
                recent_facilitator_acts,
            )
        return self._build_messages_gmit(
            context,
            n_turn,
            total_turns,
            theme,
            fewshot_pairs,
            recent_facilitator_acts,
        )

    def next(
        self,
        context: str,
        temperature: float = 0.7,
        n_turn: int = 0,
        total_turns: int = 10,
        theme: Optional[str] = None,
        fewshot_pairs: Optional[List[Dict[str, str]]] = None,
        requested: Optional[str] = None,
        allowed_dialogue_acts: Optional[List[str]] = None,
        recent_facilitator_acts: Optional[List[str]] = None,
    ) -> Dict[str, str]:
        # 1. Base Message
        msgs = self._build_messages(
            context, n_turn, total_turns, theme, fewshot_pairs, recent_facilitator_acts
        )
        original_system_prompt = msgs[0]["content"]

        attempt = 0
        max_retries = 5

        while attempt < max_retries:
            current_temp = (
                temperature if attempt == 0 else min(1.0, temperature + 0.1 * attempt)
            )
            # Escalate repetition penalty on retries
            current_rep_pen = 1.05 + (0.1 * attempt) if attempt > 0 else 1.05

            try:
                raw = self.llm.chat(
                    msgs, temperature=current_temp, repetition_penalty=current_rep_pen
                )
                obj = extract_first_json_obj(raw)

                if obj:
                    cat, txt = read_category_and_text(obj)
                    txt = _trim_to_word_limit(txt)
                    cat = normalize_participant_category(cat).value

                    # --- Repetition Check ---
                    if self._recent_texts and any(
                        too_similar(txt, prev) for prev in self._recent_texts[-5:]
                    ):
                        print(
                            f"[Participant] Repetition detected (attempt {attempt}). Retrying..."
                        )
                        avoid = "; ".join(self._recent_texts[-5:])
                        warning = (
                            f"**SYSTEM ERROR:** You just repeated a previous phrase. "
                            f"Do NOT use these phrases: {avoid}. Generate something new.\n\n"
                        )
                        msgs[0]["content"] = warning + original_system_prompt
                        attempt += 1
                        continue

                    self._recent_texts.append(txt)
                    return {"category": cat, "text": txt}

                else:
                    print(
                        f"[Participant] JSON Parse Failed (Attempt {attempt}). Retrying..."
                    )
                    warning = (
                        "**SYSTEM ERROR:** Your last response was not valid JSON. "
                        'You MUST return strictly one JSON object: {"Category": ..., "Participant\'s Utterance": ...}\n\n'
                    )
                    msgs[0]["content"] = warning + original_system_prompt
                    attempt += 1

            except Exception as e:
                print(f"[Participant] LLM Error (Attempt {attempt}): {e}. Retrying...")
                time.sleep(1)
                attempt += 1

        # --- FALLBACK (Break the loop) ---
        print("[Participant] Max retries reached. Returning fallback response.")
        return {"category": "Backchannel", "text": "..."}
