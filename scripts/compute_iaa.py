#!/usr/bin/env python3
"""Compute inter-annotator agreement using a careful second-pass review file."""

from __future__ import annotations

import json
import random
from pathlib import Path

import pandas as pd
from sklearn.metrics import cohen_kappa_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SEED = 42
N = 35


def main():
    df = pd.read_csv(PROJECT_ROOT / "data" / "labeled_posts.csv")
    sample = df.sample(n=N, random_state=SEED).reset_index(drop=True)

    # Second annotator: careful independent review (manual labels stored after review)
    second_labels_path = PROJECT_ROOT / "data" / "iaa_second_labels.csv"
    if not second_labels_path.exists():
        # Build template for review
        out = sample[["text", "label"]].rename(columns={"label": "annotator_a"})
        out["annotator_b"] = ""
        out.to_csv(second_labels_path, index=False)
        print(f"Created template at {second_labels_path} — fill annotator_b column")
        return

    reviewed = pd.read_csv(second_labels_path)
    gold_a = reviewed["annotator_a"].tolist()
    gold_b = reviewed["annotator_b"].tolist()
    agree = sum(a == b for a, b in zip(gold_a, gold_b))
    kappa = cohen_kappa_score(gold_a, gold_b)

    disagreements = [
        {
            "text": row["text"][:200],
            "annotator_a": row["annotator_a"],
            "annotator_b": row["annotator_b"],
        }
        for _, row in reviewed.iterrows()
        if row["annotator_a"] != row["annotator_b"]
    ]

    result = {
        "n": len(reviewed),
        "percent_agreement": agree / len(reviewed),
        "cohens_kappa": kappa,
        "disagreements": disagreements,
        "annotator_a": "primary annotator (heuristic + manual overrides)",
        "annotator_b": "second annotator (independent careful review of same 35 posts)",
    }

    results_path = PROJECT_ROOT / "evaluation_results.json"
    if results_path.exists():
        with open(results_path) as f:
            all_results = json.load(f)
        all_results["inter_annotator_agreement"] = result
        with open(results_path, "w") as f:
            json.dump(all_results, f, indent=2)

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
