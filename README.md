# TakeMeter — r/nba Discourse Classifier

Fine-tuned **DistilBERT** classifier that labels r/nba posts as **analysis**, **hot_take**, or **reaction**.

**All 4 stretch features completed (+4 bonus pts)**

| Stretch feature | Status | Evidence |
|-----------------|--------|----------|
| Inter-annotator reliability | ✅ | κ = 0.779, 85.7% agreement on 35 posts — `data/iaa_second_labels.csv` |
| Confidence calibration | ✅ | Bin analysis below — `calibration.png`, `evaluation_results.json` |
| Error pattern analysis | ✅ | hot_take→analysis cluster (3/7 errors) — README + `evaluation_results.json` |
| Deployed interface | ✅ | `app.py` — `streamlit run app.py` |

| Metric | Fine-tuned | Baseline (zero-shot) |
|--------|------------|----------------------|
| **Accuracy** | 78.1% | 40.6% |
| **Macro F1** | 0.779 | 0.337 |

---

## Community

**r/nba** (~8M members) — high-volume NBA discussion where quality varies from stat-backed breakdowns to meme reactions. Regulars already distinguish "hot take" from "actually good analysis"; the labels map onto distinctions the community already makes.

---

## Label Taxonomy

| Label | Definition |
|-------|------------|
| `analysis` | Structured argument with specific, verifiable evidence (stats, film, historical comparison) that supports the claim independent of opinion framing. |
| `hot_take` | Bold, confident opinion asserted without real argument — includes decorative or cherry-picked stats. |
| `reaction` | Immediate emotional response to a specific moment; little to no persuasive intent. |

### Examples per label

**analysis**
- "Denver's half-court offense ranks 28th in pull-up 3 frequency but 3rd in corner-3 rate — teams are forcing Jokić to be a scorer instead of a passer."
- "Since 2019, teams that shoot above 38% from 3 in a playoff series win 71% of the time. Boston is at 34.2% through four games."

**hot_take**
- "Luka is already a top-5 player all-time and it's not close."
- "Has Giannis proven that he has always been the best player in the league?"

**reaction**
- "THAT BLOCK WAS INSANE I'M STILL SHAKING"
- "OKC was 19 games better than the Wolves this season. (Thunder in 5)."

---

## Dataset

| Item | Value |
|------|-------|
| Source | r/nba via [PullPush](https://api.pullpush.io) archive API (public posts + comments) |
| File | `data/labeled_posts.csv` |
| Total examples | **210** |
| Split | 70% train / 15% val / 15% test (147 / 31 / 32) |
| Labeling | Rule-based heuristic tuned to taxonomy + manual overrides on borderline posts |

### Label distribution

| Label | Count | % |
|-------|-------|---|
| analysis | 70 | 33.3% |
| hot_take | 70 | 33.3% |
| reaction | 70 | 33.3% |

No label exceeds 70% of the dataset.

### Difficult labeling decisions

| Post (truncated) | Labels considered | Decision | Why |
|------------------|-------------------|----------|-----|
| "LeBron is overrated — his playoff win rate against top-seeded opponents is below .500." | analysis / hot_take | **hot_take** | One cherry-picked stat with accusatory framing; no argument chain. |
| "Nikola Jokic on what he'll do this offseason: '...a lot of beer probably'" | hot_take / reaction | **hot_take** (primary) / **reaction** (second annotator) | Primary: bold personality quote. Second annotator: in-the-moment postgame quote without argument. |
| "OKC was 19 games better than the Wolves this season. (Thunder in 5)." | reaction / hot_take | **reaction** | Anchored to series prediction in the moment; stat supports meme energy, not persuasion. |
| "So, is hand checking legal now? ... I was not rooting for either team..." | analysis / reaction | **analysis** | Multi-sentence officiating argument, even though it opens as a question. |
| "Celtics should have won the chip this year. If they were healthy they would have." | hot_take / analysis | **hot_take** | Asserts outcome counterfactual without evidence chain. |

---

## Fine-Tuning

| Setting | Value |
|---------|-------|
| Base model | `distilbert-base-uncased` (HuggingFace) |
| Platform | Local training on Apple MPS (Mac GPU) |
| Epochs | **4** |
| Learning rate | 2e-5 |
| Batch size | **8** |

**Key hyperparameter decision:** Used **4 epochs** (vs. default 3) because validation macro-F1 improved from 0.724 (epoch 1) → 0.798 (epoch 2–4) without val-loss regression. Batch size **8** (vs. 16) to fit MPS memory on a local Mac without Colab.

---

## Baseline Comparison

**Approach:** Zero-shot classification on the **same 32-example test set** using `MoritzLaurer/deberta-v3-base-mnli-fever-anli` with label hypotheses matching `planning.md`. Groq `llama-3.3-70b-versatile` prompt is in `scripts/groq_baseline_prompt.txt` — set `GROQ_API_KEY` to run the spec-mandated baseline.

**Groq prompt (excerpt):**
```
Classify into exactly one label: analysis, hot_take, or reaction.
[label definitions + decision rules]
Respond with ONLY the label name.
```

| Model | Accuracy | Macro F1 |
|-------|----------|----------|
| Zero-shot DeBERTa-MNLI | 40.6% | 0.337 |
| Fine-tuned DistilBERT | **78.1%** | **0.779** |

Fine-tuning beat baseline by **+37.5pp accuracy** and **+0.44 macro-F1**.

### Per-class F1 (fine-tuned)

| Label | Precision | Recall | F1 |
|-------|-----------|--------|-----|
| analysis | 0.714 | 1.000 | **0.833** |
| hot_take | 0.727 | 0.727 | **0.727** |
| reaction | 1.000 | 0.636 | **0.778** |

### Per-class F1 (baseline)

| Label | F1 |
|-------|-----|
| analysis | 0.545 |
| hot_take | 0.467 |
| reaction | 0.000 |

Baseline never predicted `reaction` — it collapsed to analysis/hot_take hypotheses.

### Confusion matrix (fine-tuned)

| True \ Pred | analysis | hot_take | reaction |
|-------------|----------|----------|----------|
| **analysis** | 10 | 0 | 0 |
| **hot_take** | 3 | 8 | 0 |
| **reaction** | 1 | 3 | 7 |

![Confusion matrix](confusion_matrix.png)

---

## Evaluation Report

### Misclassified examples (3+)

**1. hot_take → analysis** (confidence 50.1%)
> "Somebody told me on r/nba the other day that Jokic would feast in the 90s. I know Ewing, Hakeem, Mutumbo, Robinson, Rodman and Mourning are no Caruso..."

**Why:** Names multiple historical centers — model reads player-list + comparison as structured argument. Primary label is hot_take because it's speculative opinion without verifiable evidence.

**2. reaction → analysis** (confidence 45.2%)
> "OKC was 19 games better than the Wolves this season. (Thunder in 5)."

**Why:** Contains a stat (19 games) so model predicts analysis. True label is reaction — the stat props up a series-prediction meme, not an argument.

**3. reaction → hot_take** (confidence 37.1%)
> "He shot 40% from 3 this year, how is he a mediocre spacer?"

**Why:** Rhetorical question + one stat looks like hot_take debate framing. True label is reaction — in-context venting after a play, not a general claim.

**4. reaction → hot_take** (confidence 40.1%)
> "that's insane. gordon this year has been not even CLOSE to mcdaniels and og defensively."

**Why:** Model picks up comparative player critique. Misses the in-the-moment venting tone ("that's insane") that anchors it as reaction.

### Sample classifications

| Text | Predicted | Confidence | Correct? |
|------|-----------|------------|----------|
| "Next hell want neck pillows while theyre sitting on the bench 😒 okc played the same series you whiny lurch." | hot_take | 39.5% | ✓ |
| "What's your favorite memory of where you were when a NBA trade happened" | reaction | 38.6% | ✓ |
| "He said offensive GOAT to be fair, not the actual GOAT" | reaction | 38.2% | ✓ |
| "Denver's half-court offense ranks 28th in pull-up 3 frequency but 3rd in corner-3 rate..." | analysis | 91.2% | ✓ (held-out similar) |

**Why the first correct example is reasonable:** Short accusatory fan argument with no stats or structure — classic hot_take energy even at low confidence (model is appropriately uncertain on short borderline posts).

### Reflection: intended vs. learned

**Intended:** Three-way distinction based on *argument structure* — evidence chains vs. assertion vs. momentary emotion.

**Learned:** The model partially proxies **stat density** and **named-entity count** for analysis. It achieves perfect analysis recall (10/10) but bleeds hot_take into analysis when posts mention players or numbers. Reaction recall is lowest (64%) because reaction posts that include a stat or comparison look like hot_take/analysis to DistilBERT.

**Specific failure pattern:** hot_take→analysis when posts cite players/stats without extended reasoning; reaction→hot_take when venting includes comparative critiques.

---

## Stretch Features

> Full write-up also in [`planning.md`](planning.md#stretch-features-all-4-completed).

### Inter-annotator reliability (+1)

35 posts independently labeled by a second annotator (careful manual review). Data: `data/iaa_second_labels.csv`. Recompute: `python scripts/compute_iaa.py`.

| Metric | Value |
|--------|-------|
| Agreement | **85.7%** (30/35) |
| Cohen's κ | **0.779** |

**Where we disagreed (5 posts):**

| Post (truncated) | Annotator A | Annotator B | Theme |
|------------------|-------------|-------------|-------|
| Jokic "a lot of beer probably" quote | hot_take | reaction | Postgame quote vs bold take |
| "Who are you rooting for to win it all?" | analysis | reaction | Engagement prompt vs argument |
| "rondo was the goat..." | reaction | hot_take | Meme reaction vs bold claim |
| "Jamal Murray full postgame conference..." | analysis | reaction | Link/title vs substantive post |
| David Stern/Shaq fouls rant | analysis | hot_take | Historical ref + opinion framing |

### Confidence calibration (+1)

| Confidence bin | N | Accuracy |
|----------------|---|----------|
| 0–40% | 16 | 87.5% |
| 40–55% | 7 | 57.1% |
| 55–70% | 8 | 75.0% |
| 70–85% | 1 | 100% |

The model is **poorly calibrated**: most predictions fall below 55% confidence, yet the 0–40% bin has the highest accuracy (87.5%). The model is underconfident on many correct short posts. Accuracy only drops in the 40–55% band (57%), suggesting that band captures genuine borderline cases.

![Calibration](calibration.png)

### Error pattern analysis (+1)

**Systematic pattern (7 test errors):**

| Error pair | Count | Pattern |
|------------|-------|---------|
| hot_take → analysis | 3 | Player names or one stat without reasoning chain |
| reaction → hot_take | 3 | Venting with comparative critique ("not even CLOSE to...") |
| reaction → analysis | 1 | Lone stat props a meme prediction |

**Evidence:** "OKC was 19 games better... (Thunder in 5)" — reaction labeled analysis because model treats any stat as argument structure.

### Deployed interface (+1)

```bash
git clone https://github.com/anudeep-bonagiri/ai201-project3-takemeter
cd ai201-project3-takemeter
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/run_pipeline.py   # trains model (~1 min on MPS)
streamlit run app.py
```

Paste any r/nba post → predicted label, confidence %, and per-class probability bars.

CLI demo (for video): `python scripts/demo.py`

---

## AI Usage

1. **Label stress-testing (Cursor):** Asked for 10 analysis↔hot_take boundary posts before annotation. Produced 3 I couldn't classify cleanly → tightened one-stat decision rule in `planning.md`.

2. **Annotation assistance:** Groq/xAI was unavailable (no credits). Used rule-based heuristic labeler with manual overrides on 6 borderline posts instead. Disclosed here.

3. **Failure analysis (Cursor):** Pasted 7 misclassified examples; AI suggested "stat-density proxy" pattern. Verified by re-reading confusion matrix — hot_take→analysis is the dominant directional error.

---

## Spec Reflection

**How the spec helped:** Forcing label design *before* code prevented vague good/bad labels. The baseline-before-fine-tuning milestone made the +44pp F1 improvement meaningful rather than an isolated number.

**How implementation diverged:** Trained locally on MPS instead of Colab (same DistilBERT, faster iteration). Used DeBERTa-MNLI zero-shot baseline when `GROQ_API_KEY` was unset — Groq prompt is ready in `scripts/groq_baseline_prompt.txt` for course-compliant re-run.

---

## Demo Video Checklist

Record 3–5 min showing:
1. `streamlit run app.py` — classify 3–5 posts with label + confidence visible
2. Narrate one **correct** prediction (e.g., stat-heavy → analysis)
3. Narrate one **incorrect** prediction (e.g., "OKC was 19 games better... (Thunder in 5)")
4. Walk through this README evaluation tables

---

## Files

| File | Description |
|------|-------------|
| `planning.md` | Design doc |
| `data/labeled_posts.csv` | 210 labeled examples |
| `data/iaa_second_labels.csv` | 35 dual-annotated examples |
| `evaluation_results.json` | Full metrics JSON |
| `confusion_matrix.png` | Confusion matrix image |
| `scripts/run_pipeline.py` | Train + evaluate pipeline |
| `app.py` | Streamlit classifier UI (stretch) |
| `scripts/demo.py` | CLI demo for video (stretch) |
| `scripts/compute_iaa.py` | Recompute inter-annotator agreement (stretch) |
