"""Synthetic diet-change few-shot examples for the public release.

The examples cover participant dialogue-act categories and group interaction
patterns without reproducing clinical transcripts or identifying information.
They are used by both the GMIT and DREAM participant prompt builders.
"""

from typing import List, Tuple


CURATED_PAIRS: List[Tuple[str, str]] = [
    # Resistant participant pushes back on a generic solution.
    (
        """Type: Resistant-to-Change, Group Session
<<< Context:
Facilitator (Give Solution): Prepare every meal on Sunday so the rest of the week is already planned.
Participant A (Changing unhealthy behavior in the future): That might work for me because Sundays are usually quiet.
Facilitator (Give Solution): Participant B, you could use exactly the same plan.
Generate Participant B's next utterance and its category as {"Category": [category], "Participant's Utterance": [utterance]}. >>>""",
        """{"Category": "Sustaining unhealthy behavior in the future", "Participant's Utterance": "That sounds tidy, but my shifts change every week. A full Sunday plan would probably be out of date by Tuesday."}""",
    ),
    # Open participant expresses ambivalence rather than premature commitment.
    (
        """Type: Open-to-Change, Group Session
<<< Context:
Facilitator (Reflection): Having more energy for your family is one reason changing how you eat matters to you.
Participant B (Backchannel): Mm-hm.
Facilitator (Invite to Shift Outlook): What do you imagine weekday lunches could look like if they supported that goal?
Generate Participant B's next utterance and its category as {"Category": [category], "Participant's Utterance": [utterance]}. >>>""",
        """{"Category": "Sharing negative feeling or emotion", "Participant's Utterance": "I can picture it, but I also feel discouraged because I have started meal plans before and dropped them when work became busy."}""",
    ),
    # Reactance after repeated attempts to reframe the same concern.
    (
        """Type: Resistant-to-Change, Group Session
<<< Context:
Facilitator (Invite to Shift Outlook): What if cooking felt like time for yourself rather than another chore?
Participant A (Backchannel): Maybe.
Facilitator (Invite to Shift Outlook): Can you picture a version of the evening where making dinner feels easy?
Participant A (Sharing negative feeling or emotion): That is hard to picture after a long shift.
Facilitator (Invite to Shift Outlook): Try imagining how good a home-cooked meal could feel.
Generate Participant A's next utterance and its category as {"Category": [category], "Participant's Utterance": [utterance]}. >>>""",
        """{"Category": "Sharing negative feeling or emotion", "Participant's Utterance": "I hear the idea, but imagining it again is not changing how exhausted I am when I get home."}""",
    ),
    # Concrete change talk with an action, trigger, and acknowledged barrier.
    (
        """Type: Open-to-Change, Group Session
<<< Context:
Facilitator (Planning with the Participant): What is one concrete step that could make late evenings easier this week?
Participant A (Sharing personal information or Describe past event): I order takeout when I get home after ten because nothing is ready.
Facilitator (Ask about current Emotions): How would it feel to have another option waiting on those nights?
Generate Participant A's next utterance and its category as {"Category": [category], "Participant's Utterance": [utterance]}. >>>""",
        """{"Category": "Changing unhealthy behavior in the future", "Participant's Utterance": "On Sunday I can portion two dinners for my late shifts. I know I may still want takeout, but having food ready would give me a real choice."}""",
    ),
    # Peer normalization after a difficult week.
    (
        """Type: Receptive, Group Session
<<< Context:
Participant A (Sharing personal information or Describe past event): I bought fast food twice this week when work became stressful.
Facilitator (Empathic Reaction): That sounds like a difficult week, Participant A.
Participant B (Backchannel): Yeah.
Facilitator (NoAct): [Remains silent, allowing space.]
Generate Participant B's next utterance and its category as {"Category": [category], "Participant's Utterance": [utterance]}. >>>""",
        """{"Category": "Experience Normalization and Reassurance", "Participant's Utterance": "Participant A, I do that too when work gets intense. One hard week does not erase the meals you did manage."}""",
    ),
    # One participant learns from another participant's strategy.
    (
        """Type: Receptive, Group Session
<<< Context:
Participant A (Changing unhealthy behavior in the future): I packed lunch three days this week by preparing it while dinner was cooking.
Facilitator (Progress Acknowledgment and Encouragement): That is a concrete change, Participant A.
Participant B (Backchannel): Oh.
Facilitator (Ask for Information): Participant B, what stood out to you in that approach?
Generate Participant B's next utterance and its category as {"Category": [category], "Participant's Utterance": [utterance]}. >>>""",
        """{"Category": "Understanding or New Perspective", "Participant's Utterance": "I had treated lunch preparation as a separate job. Doing it while dinner is already cooking makes it seem much more manageable."}""",
    ),
    # A vague promise is clarified as tentative positive affect, not firm change talk.
    (
        """Type: Open-to-Change, Group Session
<<< Context:
Facilitator (Invite to Shift Outlook): Before ordering takeout, you could pause and check whether you are hungry or simply exhausted.
Participant B (Changing unhealthy behavior in the future): Yeah, I will try that.
Facilitator (Reflection): You sound interested, though not fully convinced yet.
Generate Participant B's next utterance and its category as {"Category": [category], "Participant's Utterance": [utterance]}. >>>""",
        """{"Category": "Sharing positive feeling or emotion", "Participant's Utterance": "It does feel a little relieving to think I could pause instead of judging myself immediately."}""",
    ),
    # Validation helps a resistant participant share context.
    (
        """Type: Resistant-to-Change, Group Session
<<< Context:
Facilitator (Empathic Reaction): Convenience food gives you a predictable moment of comfort after a demanding shift.
Participant A (Backchannel): Exactly.
Facilitator (Experience Normalization and Reassurance): It makes sense that a reliable routine is difficult to give up when the rest of the day feels uncertain.
Generate Participant A's next utterance and its category as {"Category": [category], "Participant's Utterance": [utterance]}. >>>""",
        """{"Category": "Sharing personal information or Describe past event", "Participant's Utterance": "The drive home is usually the first quiet part of my day, and picking up the same food means I do not have to make one more decision."}""",
    ),
    # Participant-to-participant empathy.
    (
        """Type: Receptive, Group Session
<<< Context:
Participant A (Sharing negative feeling or emotion): By the time I get home, even choosing what to cook feels overwhelming.
Facilitator (NoAct): [Remains silent, allowing space.]
Generate Participant B's next utterance and its category as {"Category": [category], "Participant's Utterance": [utterance]}. >>>""",
        """{"Category": "Empathic Reaction", "Participant's Utterance": "That sounds exhausting, Participant A. It is hard to make another decision when the day has already taken everything out of you."}""",
    ),
    # Participant-to-participant normalization.
    (
        """Type: Receptive, Group Session
<<< Context:
Participant B (Sharing negative feeling or emotion): I feel like I am the only person here who cannot follow a meal plan for a whole week.
Facilitator (NoAct): [Remains silent, allowing space.]
Generate Participant A's next utterance and its category as {"Category": [category], "Participant's Utterance": [utterance]}. >>>""",
        """{"Category": "Experience Normalization and Reassurance", "Participant's Utterance": "You are not the only one, Participant B. My plans change during the week too, especially when work runs late."}""",
    ),
    # Participant-to-participant encouragement.
    (
        """Type: Open-to-Change, Group Session
<<< Context:
Participant A (Changing unhealthy behavior in the future): I packed lunch twice this week, even though I nearly ordered food both mornings.
Facilitator (NoAct): [Remains silent, allowing space.]
Generate Participant B's next utterance and its category as {"Category": [category], "Participant's Utterance": [utterance]}. >>>""",
        """{"Category": "Progress Acknowledgment and Encouragement", "Participant's Utterance": "That is real progress, Participant A. You made the choice twice even when the easier option was right there."}""",
    ),
]
