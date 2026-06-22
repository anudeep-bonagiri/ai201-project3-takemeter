#!/usr/bin/env python3
"""Demo script for TakeMeter video — classifies example posts with confidence."""

from __future__ import annotations

import sys
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_ROOT / "models" / "distilbert-takemeter"

DEMO_POSTS = [
    (
        "Denver's half-court offense ranks 28th in pull-up 3 frequency but 3rd in corner-3 rate.",
        "analysis",
        "Multi-stat tactical comparison — clear analysis.",
    ),
    (
        "Luka is already a top-5 player all-time and it's not close.",
        "hot_take",
        "Bold superlative claim with no evidence chain.",
    ),
    (
        "THAT BLOCK WAS INSANE I'M STILL SHAKING",
        "reaction",
        "Pure in-the-moment emotional response.",
    ),
    (
        "OKC was 19 games better than the Wolves this season.\n\n(Thunder in 5).",
        "reaction",
        "WRONG if model predicts analysis — stat props a meme prediction.",
    ),
    (
        "He shot 40% from 3 this year, how is he a mediocre spacer?",
        "reaction",
        "WRONG if model predicts hot_take — contextual venting, not a take.",
    ),
]


def main():
    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR))
    model = AutoModelForSequenceClassification.from_pretrained(str(MODEL_DIR))
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model.to(device).eval()

    print("=" * 60)
    print("TakeMeter Demo — Fine-tuned DistilBERT")
    print("=" * 60)

    for text, gold, note in DEMO_POSTS:
        enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=256)
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.no_grad():
            probs = torch.softmax(model(**enc).logits, dim=-1).cpu().numpy()[0]
        pred_id = int(probs.argmax())
        label = model.config.id2label[pred_id]
        conf = float(probs[pred_id])
        mark = "✓" if label == gold else "✗"
        print(f"\n{mark} Gold: {gold} | Predicted: {label} ({conf:.1%})")
        print(f"   Text: {text[:80]}{'...' if len(text)>80 else ''}")
        print(f"   Note: {note}")


if __name__ == "__main__":
    main()
