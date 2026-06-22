"""Zero-shot baseline: Groq llama-3.3-70b when available, else local DeBERTa-MNLI."""

from __future__ import annotations

import os

VALID_LABELS = ["analysis", "hot_take", "reaction"]

HYPOTHESIS = {
    "analysis": "This post makes a structured argument with specific verifiable stats or tactical evidence.",
    "hot_take": "This post is a bold opinion stated without real argument, maybe with decorative stats.",
    "reaction": "This post is an immediate emotional reaction to a specific moment with little argument.",
}

_classifier = None


def _groq_available() -> bool:
    return bool(os.getenv("GROQ_API_KEY"))


def _classify_groq(text: str) -> tuple[str, str]:
    from llm_client import classify_text as groq_classify

    label, raw = groq_classify(text, provider="groq", temperature=0.0)
    return label or "hot_take", raw


def _get_classifier():
    global _classifier
    if _classifier is None:
        from transformers import pipeline

        _classifier = pipeline(
            "zero-shot-classification",
            model="MoritzLaurer/deberta-v3-base-mnli-fever-anli",
            device=-1,
        )
    return _classifier


def _classify_local(text: str) -> tuple[str, str]:
    clf = _get_classifier()
    labels = list(HYPOTHESIS.keys())
    hypotheses = [HYPOTHESIS[l] for l in labels]
    result = clf(text[:1500], candidate_labels=hypotheses, multi_label=False)
    best_hyp = result["labels"][0]
    score = result["scores"][0]
    for k, v in HYPOTHESIS.items():
        if v == best_hyp:
            return k, f"{k} ({score:.3f})"
    return labels[0], str(score)


def classify_text(text: str) -> tuple[str, str]:
    if _groq_available():
        return _classify_groq(text)
    return _classify_local(text)


def classify_batch(texts: list[str]) -> list[tuple[str, str]]:
    return [classify_text(t) for t in texts]


def baseline_description() -> str:
    if _groq_available():
        return "Groq llama-3.3-70b-versatile zero-shot with taxonomy prompt (scripts/groq_baseline_prompt.txt)"
    return (
        "Local zero-shot DeBERTa-MNLI (MoritzLaurer/deberta-v3-base-mnli-fever-anli) with label "
        "hypotheses matching planning.md definitions. Groq API key not set — set GROQ_API_KEY to "
        "run the spec-mandated llama-3.3-70b-versatile baseline."
    )
