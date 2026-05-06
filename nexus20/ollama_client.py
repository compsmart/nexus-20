"""Tiny Ollama HTTP client.

Self-contained so nexus-20 has no dependency on the sibling bench harness.
Mirrors the call shape of bench/slm/qwen_backbone.py but lives in this repo.
"""
from __future__ import annotations

import json
import logging
import os
import threading
import time
from typing import Iterator, Optional

logger = logging.getLogger("nexus20.ollama")

DEFAULT_MODEL = os.environ.get("NEXUS20_OLLAMA_MODEL", "qwen36-text")
DEFAULT_HOST = os.environ.get("NEXUS20_OLLAMA_HOST", "http://localhost:11434")

_LOCK = threading.Lock()
_LOADED: set[str] = set()


def _post(path: str, payload: dict, *, timeout: float = 600.0,
          host: Optional[str] = None) -> dict:
    import requests
    h = host or DEFAULT_HOST
    r = requests.post(f"{h}{path}", json=payload, timeout=timeout)
    r.raise_for_status()
    return r.json()


def warm(model: Optional[str] = None, host: Optional[str] = None) -> None:
    """Trigger Ollama to load the model into VRAM (idempotent)."""
    chosen = model or DEFAULT_MODEL
    if chosen in _LOADED:
        return
    with _LOCK:
        if chosen in _LOADED:
            return
        logger.info("warming %s via %s", chosen, host or DEFAULT_HOST)
        _post("/api/generate",
              {"model": chosen, "prompt": "", "keep_alive": "30m"},
              timeout=600.0, host=host)
        _LOADED.add(chosen)


def generate(prompt: str, *,
             max_new_tokens: int = 256,
             system: Optional[str] = None,
             model: Optional[str] = None,
             host: Optional[str] = None,
             temperature: float = 0.0,
             num_ctx: int = 8192,
             json_format: bool = False) -> str:
    """Single-shot deterministic generation."""
    warm(model, host)
    chosen = model or DEFAULT_MODEL
    payload = {
        "model": chosen,
        "prompt": prompt,
        "stream": False,
        "keep_alive": "30m",
        "options": {
            "temperature": temperature,
            "num_predict": max_new_tokens,
            "num_ctx": num_ctx,
        },
    }
    if system:
        payload["system"] = system
    if json_format:
        payload["format"] = "json"

    resp = _post("/api/generate", payload, timeout=600.0, host=host)
    raw = (resp.get("response") or "").strip()
    if "<think>" in raw and "</think>" in raw:
        raw = raw.split("</think>", 1)[1].strip()
    return raw


def generate_stream(prompt: str, *,
                    max_new_tokens: int = 2048,
                    system: Optional[str] = None,
                    model: Optional[str] = None,
                    host: Optional[str] = None,
                    temperature: float = 0.0,
                    num_ctx: int = 8192,
                    json_format: bool = False) -> Iterator[str]:
    """Yield text fragments as Ollama streams them. Strips <think>…</think>."""
    import requests
    warm(model, host)
    chosen = model or DEFAULT_MODEL
    payload = {
        "model": chosen,
        "prompt": prompt,
        "stream": True,
        "keep_alive": "30m",
        "options": {
            "temperature": temperature,
            "num_predict": max_new_tokens,
            "num_ctx": num_ctx,
        },
    }
    if system:
        payload["system"] = system
    if json_format:
        payload["format"] = "json"

    h = host or DEFAULT_HOST
    in_think = False
    with requests.post(f"{h}/api/generate", json=payload, stream=True,
                       timeout=600.0) as r:
        r.raise_for_status()
        for line in r.iter_lines(decode_unicode=True):
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            chunk = obj.get("response", "")
            if not chunk:
                if obj.get("done"):
                    break
                continue
            # cheap think-block stripping across chunks
            if "<think>" in chunk:
                in_think = True
                chunk = chunk.split("<think>", 1)[0]
            if in_think:
                if "</think>" in chunk:
                    in_think = False
                    chunk = chunk.split("</think>", 1)[1]
                else:
                    continue
            if chunk:
                yield chunk
            if obj.get("done"):
                break


def is_reachable(host: Optional[str] = None, *, timeout: float = 2.0) -> bool:
    """Quick health check; returns True if Ollama responds."""
    import requests
    h = host or DEFAULT_HOST
    try:
        r = requests.get(f"{h}/api/tags", timeout=timeout)
        return r.status_code == 200
    except Exception:
        return False
