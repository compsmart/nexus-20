"""Deterministic extractive reader; SLM injection point.

Same shape as nexus19.reader.Qwen3Reader so the bench shim can drop in.
"""

from __future__ import annotations

from typing import Sequence


class ExtractiveReader:
    """Returns the terminal of the chain — i.e. the actual answer.

    For multi-valued answers the pipeline returns AnswerSet directly; this
    reader is only invoked when collapsing one branch to a string.
    """

    def __init__(self) -> None:
        pass

    def answer(self, question: str, chain: Sequence[dict]) -> str | None:
        if not chain:
            return None
        last = chain[-1]
        obj = last.get("object") if isinstance(last, dict) else getattr(last, "object", None)
        return str(obj) if obj is not None else None
