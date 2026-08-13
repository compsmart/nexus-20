"""Chat composer — picks LLM backend, builds prompt, streams tokens.

Backend selection (NEXUS20_CHAT_BACKEND):
  auto    — Gemini if GOOGLE_API_KEY is set + google-genai installed; else qwen.
  gemini  — force Gemini; raises if unavailable.
  qwen    — force local Ollama qwen.

System-prompt template lives here so the same shape is used by both backends.
Caller passes the raw evidence list (subject_label, relation, object_label) and
chat history (list of {role, text}); composer formats and calls the selected
backend's generate_stream.
"""
from __future__ import annotations

import logging
import os
from typing import Iterable, Iterator, Optional, Sequence

from . import gemini_client, ollama_client

logger = logging.getLogger("nexus20.chat_composer")


SYSTEM_PROMPT = """\
You are a memory-augmented assistant backed by nexus-20.
Answer the user using ONLY the facts retrieved below. If the facts are
insufficient, say "I don't have enough information about that in memory."
Never invent entities or relations. Be conversational but grounded — quote
or paraphrase a fact when you use it. Keep responses concise unless asked
for detail.
"""

# Hard caps — prevent runaway tokens/context.
MAX_EVIDENCE = 8
MAX_HISTORY_PAIRS = 6


def _select_backend() -> str:
    """Resolve NEXUS20_CHAT_BACKEND to a concrete backend tag."""
    pref = (os.environ.get("NEXUS20_CHAT_BACKEND") or "auto").lower()
    if pref == "gemini":
        return "gemini"
    if pref == "qwen":
        return "qwen"
    # auto
    if gemini_client.is_available():
        return "gemini"
    return "qwen"


def render_evidence(evidence: Sequence[dict], *, limit: int = MAX_EVIDENCE) -> str:
    """Render a list of fact dicts as a numbered block.

    Each fact dict is expected to have ``subject_label``, ``relation``,
    ``object_label`` keys (the shape produced by ``WebState._retrieve_evidence``).
    """
    if not evidence:
        return "(no facts retrieved)"
    lines: list[str] = []
    for i, f in enumerate(list(evidence)[:limit], 1):
        s = str(f.get("subject_label") or f.get("subject") or "?")
        r = str(f.get("relation") or "?").replace("_", " ")
        o = str(f.get("object_label") or f.get("object") or "?")
        lines.append(f"{i}. {s} — {r} — {o}")
    return "\n".join(lines)


def trim_history(history: Sequence[dict], *,
                  pairs: int = MAX_HISTORY_PAIRS) -> list[dict]:
    """Keep at most ``pairs`` user/assistant turn pairs (most recent)."""
    if not history:
        return []
    keep = pairs * 2
    return list(history)[-keep:]


def build_user_prompt(evidence_block: str, user_message: str) -> str:
    """The single user-side message we hand the model alongside chat history.

    System instructions go via the system_instruction config field (Gemini)
    or the system field (Ollama). The evidence block is part of the *user*
    turn so the model treats it as context for THIS turn rather than a
    persistent rule.
    """
    return (
        "Facts retrieved this turn:\n"
        f"{evidence_block}\n\n"
        f"User: {user_message}"
    )


# ─────────────────────────────────────────────────────────────────────────────
# Streaming entry point
# ─────────────────────────────────────────────────────────────────────────────

def compose_stream(*,
                   user_message: str,
                   evidence: Sequence[dict],
                   history: Optional[Sequence[dict]] = None,
                   backend: Optional[str] = None,
                   system: Optional[str] = None,
                   temperature: float = 0.2,
                   max_output_tokens: int = 512) -> Iterator[str]:
    """Yield assistant tokens for one turn.

    Picks backend via ``backend`` arg or NEXUS20_CHAT_BACKEND.
    """
    chosen = (backend or _select_backend()).lower()
    sys_prompt = system if system is not None else SYSTEM_PROMPT
    history_t = trim_history(history or [])
    evidence_block = render_evidence(evidence)
    prompt = build_user_prompt(evidence_block, user_message)

    if chosen == "gemini":
        yield from gemini_client.generate_stream(
            prompt,
            system=sys_prompt,
            history=history_t,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
        )
        return

    # qwen via Ollama. Ollama's /api/generate doesn't support multi-turn
    # natively the same way; we serialize history into the prompt body.
    convo_lines: list[str] = []
    for turn in history_t:
        role = "USER" if (turn.get("role") or "user").lower() == "user" else "ASSISTANT"
        text = str(turn.get("text") or "").strip()
        if text:
            convo_lines.append(f"{role}: {text}")
    if convo_lines:
        convo_block = "\n".join(convo_lines) + "\n"
    else:
        convo_block = ""
    full_prompt = (
        f"{convo_block}"
        f"{prompt}\n"
        "ASSISTANT:"
    )
    yield from ollama_client.generate_stream(
        full_prompt,
        system=sys_prompt,
        max_new_tokens=max_output_tokens,
        temperature=temperature,
    )


def selected_backend() -> str:
    """Return the currently-selected backend tag (for telemetry / UI)."""
    return _select_backend()


def is_any_available() -> bool:
    """At least one backend is reachable (used by web layer to surface a
    no-LLM banner if neither path is configured)."""
    if gemini_client.is_available():
        return True
    return ollama_client.is_reachable()
