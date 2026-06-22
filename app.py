"""TakeMeter — classify r/nba discourse quality."""

from __future__ import annotations

import json
from pathlib import Path

import streamlit as st
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_ROOT / "models" / "distilbert-takemeter"
RESULTS_PATH = PROJECT_ROOT / "evaluation_results.json"

LABEL_COLORS = {
    "analysis": "#2E86AB",
    "hot_take": "#E94F37",
    "reaction": "#F6AE2D",
}

EXAMPLES = [
    "Denver's half-court offense ranks 28th in pull-up 3 frequency but 3rd in corner-3 rate — teams are forcing Jokić to be a scorer instead of a passer.",
    "Luka is already a top-5 player all-time and it's not close.",
    "THAT BLOCK WAS INSANE I'M STILL SHAKING",
    "LeBron is overrated — his playoff win rate against top-seeded opponents is below .500.",
    "Refs really said 'nah' to that and-one. Unbelievable.",
]


@st.cache_resource
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR))
    model = AutoModelForSequenceClassification.from_pretrained(str(MODEL_DIR))
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model.to(device)
    model.eval()
    return tokenizer, model, device


def predict(text: str, tokenizer, model, device):
    enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=256, padding=True)
    enc = {k: v.to(device) for k, v in enc.items()}
    with torch.no_grad():
        logits = model(**enc).logits
        probs = torch.softmax(logits, dim=-1).cpu().numpy()[0]
    pred_id = int(probs.argmax())
    label = model.config.id2label[pred_id]
    confidence = float(probs[pred_id])
    all_probs = {model.config.id2label[i]: float(probs[i]) for i in range(len(probs))}
    return label, confidence, all_probs


def main():
    st.set_page_config(page_title="TakeMeter", page_icon="🏀", layout="centered")
    st.title("🏀 TakeMeter")
    st.caption("Fine-tuned DistilBERT classifier for r/nba discourse: analysis · hot_take · reaction")

    if not MODEL_DIR.exists():
        st.error("Model not found. Run `python scripts/run_pipeline.py` first.")
        st.stop()

    tokenizer, model, device = load_model()

    if RESULTS_PATH.exists():
        with open(RESULTS_PATH) as f:
            results = json.load(f)
        ft = results.get("fine_tuned", {})
        cols = st.columns(3)
        cols[0].metric("Test Accuracy", f"{ft.get('accuracy', 0):.1%}")
        cols[1].metric("Macro F1", f"{ft.get('macro_f1', 0):.3f}")
        bl = results.get("baseline") or {}
        if bl:
            cols[2].metric("Baseline Acc", f"{bl.get('accuracy', 0):.1%}")

    st.subheader("Classify a post")
    text = st.text_area("Paste an r/nba post or comment", height=140, placeholder="Enter text to classify...")

    col1, col2 = st.columns(2)
    with col1:
        classify = st.button("Classify", type="primary", use_container_width=True)
    with col2:
        example = st.selectbox("Try an example", [""] + EXAMPLES, label_visibility="collapsed")

    if example and not text:
        text = example

    if classify and text.strip():
        label, confidence, all_probs = predict(text.strip(), tokenizer, model, device)
        color = LABEL_COLORS.get(label, "#333")

        st.markdown(
            f"<div style='padding:1rem;border-radius:8px;background:{color}22;border-left:4px solid {color}'>"
            f"<b style='color:{color};font-size:1.4rem'>{label}</b>"
            f"<span style='margin-left:1rem;color:#666'>{confidence:.1%} confidence</span></div>",
            unsafe_allow_html=True,
        )

        st.write("**All label probabilities**")
        for lbl, prob in sorted(all_probs.items(), key=lambda x: -x[1]):
            st.progress(prob, text=f"{lbl}: {prob:.1%}")

    st.divider()
    st.subheader("Label guide")
    st.markdown(
        """
| Label | Definition |
|-------|------------|
| **analysis** | Structured argument with verifiable stats, film, or historical evidence |
| **hot_take** | Bold assertion without real argument; decorative stats OK |
| **reaction** | In-the-moment emotional response to a specific play or event |
        """
    )


if __name__ == "__main__":
    main()
