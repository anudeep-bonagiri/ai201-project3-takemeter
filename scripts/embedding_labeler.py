"""Embedding-based second annotator for inter-rater reliability."""

from __future__ import annotations

import numpy as np

CANONICAL = {
    "analysis": [
        "Denver's half-court offense ranks 28th in pull-up 3 frequency but 3rd in corner-3 rate — teams are forcing Jokić to be a scorer instead of a passer.",
        "Since 2019, teams that shoot above 38% from 3 in a playoff series win 71% of the time. Boston is at 34.2% through four games.",
        "Conference Finals Teams Starting Lineups Ranked by Net Rating with minutes per game and PIE stats in a table format.",
    ],
    "hot_take": [
        "Luka is already a top-5 player all-time and it's not close. People who disagree just don't watch him.",
        "LeBron is overrated — his playoff win rate against top-seeded opponents is below .500.",
        "The league is rigged for big markets. Small-market teams will never win again.",
    ],
    "reaction": [
        "THAT BLOCK WAS INSANE I'M STILL SHAKING",
        "Refs really said 'nah' to that and-one. Unbelievable.",
        "Embiid choked again tonight, man. I can't watch this.",
    ],
}

_model = None
_exemplar_emb = None
_exemplar_labels = None


def _load():
    global _model, _exemplar_emb, _exemplar_labels
    if _model is not None:
        return
    from sentence_transformers import SentenceTransformer

    _model = SentenceTransformer("all-MiniLM-L6-v2")
    texts, labels = [], []
    for label, examples in CANONICAL.items():
        for ex in examples:
            texts.append(ex)
            labels.append(label)
    _exemplar_emb = _model.encode(texts, normalize_embeddings=True)
    _exemplar_labels = labels


def label_text(text: str) -> str:
    _load()
    emb = _model.encode([text], normalize_embeddings=True)[0]
    sims = emb @ _exemplar_emb.T
    best_idx = int(np.argmax(sims))
    return _exemplar_labels[best_idx]


def label_batch(texts: list[str]) -> list[str]:
    return [label_text(t) for t in texts]
