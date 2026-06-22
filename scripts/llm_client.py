"""Shared LLM client for labeling, baseline, and second-annotator runs."""

from __future__ import annotations

import os
import re
import time
from pathlib import Path

from dotenv import load_dotenv

VALID_LABELS = {"analysis", "hot_take", "reaction"}

PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")
load_dotenv(PROJECT_ROOT.parent / "ai201-project1-unofficial-guide" / ".env")


def load_prompt_template() -> str:
    path = PROJECT_ROOT / "scripts" / "groq_baseline_prompt.txt"
    return path.read_text(encoding="utf-8")


def parse_label(response: str) -> str | None:
    text = response.strip().lower()
    text = re.sub(r"[^a-z_]", " ", text)
    for label in VALID_LABELS:
        if label in text.split():
            return label
    if "hot take" in response.lower() or "hottake" in text.replace(" ", ""):
        return "hot_take"
    return None


def _groq_client():
    from groq import Groq

    key = os.getenv("GROQ_API_KEY")
    if not key:
        return None
    return Groq(api_key=key)


def _openai_compat_client():
    from openai import OpenAI

    key = os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY")
    if not key:
        return None
    base = os.getenv("LLM_BASE_URL", "https://api.openai.com/v1")
    return OpenAI(api_key=key, base_url=base)


def classify_text(
    text: str,
    *,
    provider: str = "auto",
    model: str | None = None,
    temperature: float = 0.0,
) -> tuple[str | None, str]:
    """Return (label, raw_response)."""
    prompt = load_prompt_template().format(TEXT=text[:3000])

    if provider in ("auto", "groq"):
        groq = _groq_client()
        if groq is not None:
            model = model or "llama-3.3-70b-versatile"
            resp = groq.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
                max_tokens=16,
            )
            raw = resp.choices[0].message.content or ""
            return parse_label(raw), raw

    if provider in ("auto", "openai"):
        client = _openai_compat_client()
        if client is not None:
            model = model or os.getenv("LLM_MODEL", "grok-3-mini")
            resp = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
                max_tokens=16,
            )
            raw = resp.choices[0].message.content or ""
            return parse_label(raw), raw

    raise RuntimeError("No LLM API key found. Set GROQ_API_KEY or LLM_API_KEY in .env")


def classify_batch(
    texts: list[str],
    *,
    provider: str = "auto",
    model: str | None = None,
    temperature: float = 0.0,
    delay: float = 0.25,
) -> list[tuple[str | None, str]]:
    results: list[tuple[str | None, str]] = []
    for i, text in enumerate(texts):
        label, raw = classify_text(
            text, provider=provider, model=model, temperature=temperature
        )
        results.append((label, raw))
        if delay and i + 1 < len(texts):
            time.sleep(delay)
    return results
