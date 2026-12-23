"""LLM provider layer: Groq (cloud) -> Ollama (local) -> none.

Both providers stream tokens. Clients are created once and reused so
the TLS connection to Groq stays warm between requests (a cold
handshake alone is ~100-300 ms).
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from collections.abc import Iterator

# Groq retires models regularly; these are the defaults as of Dec 2026.
# Each call falls back to the other model if one is unavailable.
GROQ_MODEL = os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b")
GROQ_FAST_MODEL = os.environ.get("GROQ_FAST_MODEL", "qwen/qwen3.8-27b")
GROQ_FALLBACK_MODEL = os.environ.get("GROQ_FALLBACK_MODEL", "qwen/qwen3.8-27b")
GROQ_REASONING_EFFORT = os.environ.get("GROQ_REASONING_EFFORT", "low")


def _model_kwargs(model: str) -> dict:
    """gpt-oss models reason before answering. Low effort keeps time to
    first token around 1 s, and include_reasoning=False keeps the
    reasoning out of the answer stream."""
    if model.startswith("openai/gpt-oss"):
        return {"reasoning_effort": GROQ_REASONING_EFFORT, "include_reasoning": False}
    return {}
OLLAMA_BASE = os.environ.get("OLLAMA_URL", "http://localhost:11434").replace("/api/chat", "").rstrip("/")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "llama3.2")

_groq_client = None
_ollama_status: tuple[float, bool] = (0.0, False)


def _groq():
    global _groq_client
    key = os.environ.get("GROQ_API_KEY", "").strip()
    if not key or key == "your_groq_api_key_here":
        return None
    if _groq_client is None:
        from groq import Groq

        _groq_client = Groq(api_key=key, timeout=60.0, max_retries=1)
    return _groq_client


def _ollama_available() -> bool:
    """Cheap, cached reachability check so an absent Ollama costs ~0 ms
    per request instead of a multi-second connect timeout."""
    global _ollama_status
    checked_at, ok = _ollama_status
    if time.time() - checked_at < 30:
        return ok
    try:
        with urllib.request.urlopen(f"{OLLAMA_BASE}/api/tags", timeout=0.5) as r:
            ok = r.status == 200
    except Exception:
        ok = False
    _ollama_status = (time.time(), ok)
    return ok


def active_provider() -> str:
    if _groq():
        return f"groq:{GROQ_MODEL}"
    if _ollama_available():
        return f"ollama:{OLLAMA_MODEL}"
    return "extractive"


def stream_chat(messages: list[dict], temperature: float = 0.2, max_tokens: int = 1024) -> tuple[str, Iterator[str]] | None:
    """Returns (provider_label, token_iterator) or None if no LLM is reachable."""
    client = _groq()
    if client is not None:
        for model in dict.fromkeys((GROQ_MODEL, GROQ_FALLBACK_MODEL)):
            try:
                stream = client.chat.completions.create(
                    model=model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    stream=True,
                    **_model_kwargs(model),
                )

                def gen(s=stream):
                    for chunk in s:
                        delta = chunk.choices[0].delta.content if chunk.choices else None
                        if delta:
                            yield delta

                return f"groq:{model}", gen()
            except Exception as e:  # model retired, rate-limited, network...
                print(f"[llm] Groq model {model} failed: {e}")

    if _ollama_available():
        try:
            payload = json.dumps(
                {
                    "model": OLLAMA_MODEL,
                    "messages": messages,
                    "stream": True,
                    "options": {"temperature": temperature, "num_predict": max_tokens},
                }
            ).encode()
            req = urllib.request.Request(
                f"{OLLAMA_BASE}/api/chat", data=payload, headers={"Content-Type": "application/json"}
            )
            resp = urllib.request.urlopen(req, timeout=120)

            def gen_ollama(r=resp):
                with r:
                    for line in r:
                        if not line.strip():
                            continue
                        data = json.loads(line)
                        piece = data.get("message", {}).get("content", "")
                        if piece:
                            yield piece
                        if data.get("done"):
                            break

            return f"ollama:{OLLAMA_MODEL}", gen_ollama()
        except Exception as e:
            print(f"[llm] Ollama failed: {e}")
    return None


def complete(messages: list[dict], max_tokens: int = 96, fast: bool = True) -> str | None:
    """Short non-streaming completion (used for query rewriting)."""
    client = _groq()
    if client is not None:
        first = GROQ_FAST_MODEL if fast else GROQ_MODEL
        for model in dict.fromkeys((first, GROQ_MODEL, GROQ_FALLBACK_MODEL)):
            try:
                out = client.chat.completions.create(
                    model=model, messages=messages, temperature=0.0,
                    # reasoning models spend tokens before the answer
                    max_tokens=max_tokens if not _model_kwargs(model) else max(max_tokens, 512),
                    **_model_kwargs(model),
                )
                return (out.choices[0].message.content or "").strip()
            except Exception as e:
                print(f"[llm] Groq completion with {model} failed: {e}")
    if _ollama_available():
        try:
            payload = json.dumps(
                {"model": OLLAMA_MODEL, "messages": messages, "stream": False,
                 "options": {"temperature": 0.0, "num_predict": max_tokens}}
            ).encode()
            req = urllib.request.Request(
                f"{OLLAMA_BASE}/api/chat", data=payload, headers={"Content-Type": "application/json"}
            )
            with urllib.request.urlopen(req, timeout=20) as r:
                return json.loads(r.read()).get("message", {}).get("content", "").strip()
        except Exception as e:
            print(f"[llm] Ollama completion failed: {e}")
    return None
