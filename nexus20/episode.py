"""Episodic memory: per-session focus stack for anaphora resolution.

This is the W3 layer that lifts S6 multi-turn EM. Self-contained so the
existing single-turn ``Pipeline.ask`` path is unchanged when ``episode=None``.

Semantic model:
- Each turn pushes the *resolved subject EID* and the *answer EID* (when the
  answer is itself an entity) onto the focus stack.
- When a new turn's intent has an empty or pronominal subject phrase, the
  stack is consulted: most-recent-first, type-filtered by the relations the
  current intent suggests.
- The stack is bounded; oldest entries are dropped.

Type-filter rationale: "she" should bind to a Person, not a City. We use the
RelationSchema to figure out which types are admissible for the parser-
suggested relations on the current turn — same machinery the tree walker
already relies on.
"""
from __future__ import annotations

import re
from collections import deque
from dataclasses import dataclass, field
from typing import Iterable, Optional, Sequence


# Pronoun classes — matched against the parser's subject_phrase. We separate
# gendered / neuter / definite-NP so the type-filter can prefer plausible
# antecedents (e.g. "she" → Person, "it" → Object/Thing/Company, "there" →
# Place).
PRONOUN_RE = re.compile(
    r"^("
    r"they|them|their|theirs|"
    r"it|its|"
    r"there|here|"
    r"he|him|his|"
    r"she|her|hers|"
    r"the\s+(company|city|country|person|place|man|woman|organization|firm|year)"
    r")$",
    re.IGNORECASE,
)

# Loose mapping pronoun → preferred entity type. Empty list = no preference.
PRONOUN_TYPE_HINT = {
    "he": ["person"], "him": ["person"], "his": ["person"],
    "she": ["person"], "her": ["person"], "hers": ["person"],
    "they": ["person", "organization", "company"],
    "them": ["person", "organization", "company"],
    "their": ["person", "organization", "company"],
    "it": ["company", "organization", "object", "thing"],
    "its": ["company", "organization", "object", "thing"],
    "there": ["city", "country", "place", "location"],
    "here": ["city", "country", "place", "location"],
}


@dataclass
class FocusEntry:
    """One push onto the focus stack."""
    eid: str
    label: str
    type: Optional[str] = None
    turn: int = 0
    role: str = "subject"  # subject | object | answer


@dataclass
class EpisodeBuffer:
    """Per-session conversational state.

    Two layers:
      - ``focus`` — bounded LRU stack of resolved entities (subjects + answers)
        used by the symbolic pipeline for anaphora resolution.
      - ``transcript`` — bounded list of {role, text} pairs used by the LLM
        chat composer to build multi-turn context.
    """
    session_id: str = "default"
    max_turns: int = 16
    max_focus: int = 12
    max_transcript: int = 24  # up to 12 user/assistant pairs
    turn: int = 0
    focus: deque[FocusEntry] = field(default_factory=deque)
    last_question: str = ""
    last_answer: str = ""
    transcript: list[dict] = field(default_factory=list)

    def push(self, entry: FocusEntry) -> None:
        # de-dupe: if this EID is already on the stack, move it to the front
        # by removing the older entry.
        for existing in list(self.focus):
            if existing.eid == entry.eid:
                self.focus.remove(existing)
                break
        self.focus.appendleft(entry)
        while len(self.focus) > self.max_focus:
            self.focus.pop()

    def push_subject(self, eid: str, label: str, type_: Optional[str] = None) -> None:
        self.push(FocusEntry(eid=eid, label=label, type=type_, turn=self.turn, role="subject"))

    def push_answer(self, eid: str, label: str, type_: Optional[str] = None) -> None:
        self.push(FocusEntry(eid=eid, label=label, type=type_, turn=self.turn, role="answer"))

    def commit_turn(self, question: str, answer: str) -> None:
        self.last_question = question
        self.last_answer = answer
        self.turn += 1

    # ── transcript ────────────────────────────────────────────────────────

    def append_message(self, role: str, text: str) -> None:
        """Append a chat-style message to the bounded transcript."""
        if not text:
            return
        self.transcript.append({"role": role, "text": text})
        if len(self.transcript) > self.max_transcript:
            # drop oldest, but keep pairs aligned by trimming from the front.
            overflow = len(self.transcript) - self.max_transcript
            del self.transcript[:overflow]

    def history_pairs(self, *, pairs: int) -> list[dict]:
        """Return up to ``pairs`` user/assistant turn pairs (most recent)."""
        if pairs <= 0 or not self.transcript:
            return []
        return list(self.transcript[-(pairs * 2):])

    # ── resolution ────────────────────────────────────────────────────────

    def candidates_for(self, surface: str,
                       *, allowed_types: Optional[Sequence[str]] = None,
                       limit: int = 3) -> list[FocusEntry]:
        """Return ranked focus-stack candidates compatible with type hints.

        Args:
            surface: the parser's subject_phrase (may be empty or pronominal)
            allowed_types: type set the new turn's relations expect (from
                RelationSchema). When provided, focus entries whose ``type``
                is not in this set are filtered out.
        """
        hints = self._type_hints(surface)
        out: list[FocusEntry] = []
        for entry in self.focus:
            if allowed_types and entry.type and entry.type.lower() not in [t.lower() for t in allowed_types]:
                continue
            if hints and entry.type and entry.type.lower() not in [h.lower() for h in hints]:
                continue
            out.append(entry)
            if len(out) >= limit:
                break
        # Fallback: ignore type filter entirely if nothing matched
        if not out:
            out = list(self.focus)[:limit]
        return out

    @staticmethod
    def _type_hints(surface: str) -> list[str]:
        s = surface.strip().lower()
        if not s:
            return []
        # peel the pronoun out of phrases like "the company"
        for token in s.split():
            if token in PRONOUN_TYPE_HINT:
                return PRONOUN_TYPE_HINT[token]
        for prefix, types in (
            ("the company", ["company", "organization"]),
            ("the city", ["city", "place"]),
            ("the country", ["country", "place"]),
            ("the person", ["person"]),
        ):
            if s.startswith(prefix):
                return types
        return []


def is_pronominal(phrase: str) -> bool:
    """True if the phrase is empty or a pronoun/definite-NP we should resolve."""
    s = phrase.strip()
    if not s:
        return True
    return bool(PRONOUN_RE.match(s.lower()))
