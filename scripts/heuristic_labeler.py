"""Rule- and feature-based labeling for r/nba posts (no API required)."""

from __future__ import annotations

import re

VALID_LABELS = ("analysis", "hot_take", "reaction")

# Strong signals
REACTION_RE = [
    re.compile(p, re.I)
    for p in [
        r"^(lol|lmao|wow|bruh|sheesh|omg|wtf)\b",
        r"!{2,}",
        r"\b(that block|that dunk|that call|that shot|this ref|these refs)\b",
        r"\b(i'm (still )?(shaking|dead|cry(ing)?)|i cannot)\b",
        r"\b(unbelievable|insane|disgusting|rigged)\b.*!?$",
        r"^\W{0,10}(yes|no|nah|yep|nope)\b",
        r"\b(choke[ds]?|choking)\b.*\b(again|tonight|today|this game)\b",
    ]
]

HOT_TAKE_RE = [
    re.compile(p, re.I)
    for p in [
        r"\b(unpopular opinion|hot take|change my mind)\b",
        r"\b(is (already |the )?(goat|best|worst|overrated|underrated))\b",
        r"\b(will never|can't win|league is (rigged|fixed))\b",
        r"\b(top[- ]?\d+|all[- ]?time)\b.*\b(and it's not close|no debate)\b",
        r"\b(trash|fraud|overrated|soft)\b.*\b(always|every time|year after year)\b",
        r"\b(most overrated|most underrated|clearly the best|no question)\b",
        r"\b(mark my words|remindme|!remindme)\b",
        r"\b(should (be|have been) (fired|traded|benched))\b",
        r"\b(isn't even (top|a top))\b",
        r"\b(i think|imo|in my opinion|personally)\b",
        r"\b(better than|worse than).{0,40}\b(curry|lebron|jordan|kobe|luka|giannis)\b",
        r"\b(only reason|whole reason|sole reason)\b",
        r"\b(media|fans?) (hate|love|dick ride|overrate)\b",
    ]
]

ANALYSIS_RE = [
    re.compile(p, re.I)
    for p in [
        r"\b(rank(s|ed|ing)?|frequency|percentage|per 100|since 20\d{2})\b",
        r"\b(offensive rating|defensive rating|true shooting|epm|raptor|per)\b",
        r"\b(\d{1,2} of (the )?(last )?\d{1,2}|average margin|win rate)\b",
        r"\d+\.\d+%",
        r"\b(half[- ]court|pick and roll|switch(es|ing)?|help defense|spacing)\b",
        r"\b(historical(ly)?|compared to|over the last \d+)\b",
        r"(\*\*20\d{2}\*\*|\n\n\*\*)",  # structured multi-year breakdowns
        r"\b(points per|rebounds per|assists per|turnover)\b",
    ]
]

NEG_ANALYSIS = [
    re.compile(p, re.I)
    for p in [
        r"^(absolutely|great|good|nice|smooth)\b",
        r"^\w{1,15}[.!]?$",
    ]
]


def score_label(text: str) -> dict[str, float]:
    t = text.strip()
    lower = t.lower()
    scores = {label: 0.0 for label in VALID_LABELS}

    for rx in REACTION_RE:
        if rx.search(t):
            scores["reaction"] += 2.0
    for rx in HOT_TAKE_RE:
        if rx.search(t):
            scores["hot_take"] += 2.0
    for rx in ANALYSIS_RE:
        if rx.search(t):
            scores["analysis"] += 2.0
    for rx in NEG_ANALYSIS:
        if rx.search(t):
            scores["analysis"] -= 1.5

    # Length / structure features
    n_words = len(t.split())
    n_sentences = max(1, len(re.split(r"[.!?]+", t)))
    n_numbers = len(re.findall(r"\d+", t))
    n_newlines = t.count("\n")

    if n_words < 15:
        scores["reaction"] += 1.5
        scores["analysis"] -= 1.0
    if n_words > 60:
        scores["analysis"] += 1.0
    if n_numbers >= 3:
        scores["analysis"] += 1.5
    elif n_numbers == 1 and n_words < 40:
        scores["hot_take"] += 1.0
        scores["analysis"] -= 0.5
    if n_newlines >= 3:
        scores["analysis"] += 1.5
    if n_words < 25 and "?" not in t and not any(rx.search(t) for rx in ANALYSIS_RE):
        scores["hot_take"] += 0.8

    # Exclamation-heavy short = reaction
    if t.count("!") >= 2 and n_words < 30:
        scores["reaction"] += 2.0

    # Opinion-heavy medium posts without deep stats -> hot_take
    opinion_words = len(re.findall(r"\b(i think|clearly|obviously|trash|overrated|underrated|best|worst)\b", lower))
    if opinion_words >= 1 and n_numbers <= 1 and 20 <= n_words <= 80:
        scores["hot_take"] += 1.5
        scores["analysis"] -= 0.5

    # ALL CAPS fragments
    caps_words = sum(1 for w in t.split() if len(w) > 2 and w.isupper())
    if caps_words >= 2:
        scores["reaction"] += 1.5

    # One-stat hot take pattern
    if re.search(r"\b(overrated|underrated|best|worst)\b", lower) and n_numbers == 1 and n_words < 35:
        scores["hot_take"] += 2.0
        scores["analysis"] -= 1.0

    # Structured tables / multi-stat breakdowns -> analysis
    if "|" in t and n_numbers >= 4:
        scores["analysis"] += 3.0
        scores["hot_take"] -= 1.0

    return scores


def label_text(text: str) -> tuple[str, str]:
    scores = score_label(text)
    label = max(scores, key=scores.get)
    margin = scores[label] - sorted(scores.values())[-2]
    notes = ""
    if margin < 1.0:
        second = sorted(scores, key=scores.get, reverse=True)[1]
        notes = f"close call vs {second} (margin={margin:.1f})"
    return label, notes


def label_batch(texts: list[str]) -> list[tuple[str, str]]:
    return [label_text(t) for t in texts]
