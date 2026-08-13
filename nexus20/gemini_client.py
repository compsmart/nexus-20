"""Tiny Gemini chat client.

Mirror of ``nexus20/ollama_client.py``: a minimal generate/generate_stream
surface so the chat composer can swap backends with one env var. Wraps
``google.genai``. Retry/backoff lifted from the existing
``GeminiExtractor._call`` (extraction.py) so we don't carry two copies.

Env:
  GOOGLE_API_KEY        — required when this backend is active
  NEXUS20_GEMINI_MODEL  — override model id (default gemini-2.5-flash-lite)
"""
from __future__ import annotations

import logging
import os
import random
import threading
import time
from typing import Iterable, Iterator, Optional, Sequence

logger = logging.getLogger("nexus20.gemini")


DEFAULT_MODEL = os.environ.get("NEXUS20_GEMINI_MODEL", "gemini-2.5-flash-lite")
_LOCK = threading.Lock()
_CLIENT: object | None = None


def _get_client(api_key: Optional[str] = None):
    """Return a cached google.genai.Client or raise."""
    global _CLIENT
    if _CLIENT is not None:
        return _CLIENT
    with _LOCK:
        if _CLIENT is not None:
            return _CLIENT
        try:
            import google.genai as genai  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "google-genai not installed. Run: pip install google-genai"
            ) from exc
        key = api_key or os.environ.get("GOOGLE_API_KEY", "")
        if not key:
            raise EnvironmentError(
                "GOOGLE_API_KEY not set; cannot use Gemini backend."
            )
        _CLIENT = genai.Client(api_key=key)
        return _CLIENT


def is_available() -> bool:
    """Cheap predicate for the composer's backend selection."""
    try:
        import google.genai  # noqa: F401
    except ImportError:
        return False
    return bool(os.environ.get("GOOGLE_API_KEY", ""))


def _is_transient(exc: BaseException) -> bool:
    msg = str(exc).upper()
    return any(s in msg for s in (
        "503", "429", "UNAVAILABLE", "RESOURCE_EXHAUSTED",
        "DEADLINE", "INTERNAL", "QUOTA",
    ))


def _make_config(*, system: Optional[str], temperature: float,
                  max_output_tokens: int):
    """Build a GenerateContentConfig honouring the system instruction."""
    from google.genai import types  # type: ignore
    kwargs: dict = {
        "temperature": float(temperature),
        "max_output_tokens": int(max_output_tokens),
    }
    if system:
        kwargs["system_instruction"] = system
    return types.GenerateContentConfig(**kwargs)


def _format_contents(history: Optional[Sequence[dict]],
                     user_message: str) -> list:
    """Convert (role, text) chat history + a final user message into the
    Gemini Content list. Roles are mapped: user → 'user', assistant → 'model'.
    """
    from google.genai import types  # type: ignore
    out = []
    for turn in history or []:
        role = (turn.get("role") or "user").lower()
        text = str(turn.get("text") or "")
        if not text:
            continue
        gemini_role = "model" if role in ("assistant", "model") else "user"
        out.append(types.Content(
            role=gemini_role,
            parts=[types.Part.from_text(text=text)],
        ))
    out.append(types.Content(
        role="user",
        parts=[types.Part.from_text(text=user_message)],
    ))
    return out


def generate(user_message: str, *,
             system: Optional[str] = None,
             history: Optional[Sequence[dict]] = None,
             model: Optional[str] = None,
             temperature: float = 0.2,
             max_output_tokens: int = 512,
             max_attempts: int = 4) -> str:
    """One-shot generation. Returns assistant reply text."""
    client = _get_client()
    cfg = _make_config(system=system, temperature=temperature,
                        max_output_tokens=max_output_tokens)
    contents = _format_contents(history, user_message)
    chosen = model or DEFAULT_MODEL

    last_err: Optional[BaseException] = None
    for attempt in range(max_attempts):
        try:
            resp = client.models.generate_content(  # type: ignore[attr-defined]
                model=chosen,
                contents=contents,
                config=cfg,
            )
            return (resp.text or "").strip()
        except Exception as exc:
            last_err = exc
            if not _is_transient(exc) and attempt > 0:
                raise
            delay = min(20.0, 1.0 * (2 ** attempt)) + random.uniform(0, 0.5)
            logger.warning("gemini generate attempt %d failed: %s (sleeping %.1fs)",
                           attempt + 1, exc, delay)
            time.sleep(delay)
    if last_err is not None:
        raise last_err
    return ""


def generate_stream(user_message: str, *,
                    system: Optional[str] = None,
                    history: Optional[Sequence[dict]] = None,
                    model: Optional[str] = None,
                    temperature: float = 0.2,
                    max_output_tokens: int = 512) -> Iterator[str]:
    """Yield text fragments as Gemini streams them."""
    client = _get_client()
    cfg = _make_config(system=system, temperature=temperature,
                        max_output_tokens=max_output_tokens)
    contents = _format_contents(history, user_message)
    chosen = model or DEFAULT_MODEL

    stream = client.models.generate_content_stream(  # type: ignore[attr-defined]
        model=chosen,
        contents=contents,
        config=cfg,
    )
    for chunk in stream:
        text = getattr(chunk, "text", None) or ""
        if text:
            yield text
