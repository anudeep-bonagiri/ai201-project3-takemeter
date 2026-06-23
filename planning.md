# TakeMeter Planning: r/nba Discourse Classifier

> Written before data collection. This document captures label design, collection strategy, evaluation plan, and AI tool usage — per Milestone 2 requirements.

---

## Community

**r/nba** — the primary NBA discussion subreddit (~8M members), where game threads, trade rumors, player debates, and postgame analysis generate thousands of text posts daily.

**Why this community fits the task:**

- Discourse is text-heavy and visibly varied: some comments cite stats and film breakdowns, others are bold one-liners, and many are pure emotional reactions to a play or call.
- Regulars already distinguish these modes informally ("that's a hot take" vs. "actually good analysis").
- Public Reddit JSON API allows collecting 200+ posts/comments without authentication.
- The boundaries are hard enough to be interesting but definable with explicit rules — unlike vague "good vs. bad take" labels.

---

## Labels

Three mutually exclusive labels grounded in how r/nba participants actually talk about comments:

### `analysis`

A post makes a structured argument using specific, verifiable evidence — stats, historical comparison, tactical observation, or film-based reasoning — where the evidence would still support the claim even if you stripped away opinion framing.

**Clear examples:**

1. "Denver's half-court offense ranks 28th in pull-up 3 frequency but 3rd in corner-3 rate — teams are forcing Jokić to be a scorer instead of a passer, and it's working because MPJ isn't spacing the weak side."
2. "Since 2019, teams that shoot above 38% from 3 in a playoff series win 71% of the time. Boston is at 34.2% through four games — that's the whole series in one number."

**Borderline example:** "LeBron is overrated — his playoff win rate against top-seeded opponents is below .500." → Could be analysis (cites a stat) or hot_take (accusatory framing, cherry-picked stat). **Decision rule below.**

### `hot_take`

A bold, confident opinion stated with minimal supporting reasoning — the claim might be true, but the post asserts rather than argues. Includes provocative framing, cherry-picked or decorative stats, or "unpopular opinion" energy without building a case.

**Clear examples:**

1. "Luka is already a top-5 player all-time and it's not close. People who disagree just don't watch him."
2. "The league is rigged for big markets. Small-market teams will never win again."

**Borderline example:** Same LeBron win-rate post as above → **hot_take** (one stat selected for effect; no argument structure; framing is accusatory).

### `reaction`

An immediate emotional response to a specific event, player, or moment. Little to no argument — the post expresses a feeling, meme energy, or in-the-moment judgment without trying to persuade.

**Clear examples:**

1. "THAT BLOCK WAS INSANE I'M STILL SHAKING"
2. "Refs really said 'nah' to that and-one. Unbelievable."

**Borderline example:** "Embiid choked again, he always disappears in the 4th." → Could be reaction (venting after a loss) or hot_take (recurring claim). **Decision rule:** If the post references a specific game/moment happening now or today → `reaction`. If it's a general recurring claim without anchoring to tonight's game → `hot_take`.

---

## Hard Edge Cases

### Edge case 1: One-stat "analysis" vs. hot take

**Type:** A post cites exactly one statistic to back a provocative claim.

**Example:** "LeBron is overrated — his playoff win rate against top-seeded opponents is below .500."

**Could be:** `analysis` (has a stat) or `hot_take` (asserts without building an argument).

**Decision rule:** If the post provides specific, verifiable evidence that would support the claim *even if you removed the opinion framing*, and the evidence is part of a reasoning chain (multiple points or contextual comparison), label `analysis`. If the evidence is vague, cherry-picked, or decorative — just enough to sound credible — label `hot_take`. The LeBron example is decorative → `hot_take`.

### Edge case 2: Postgame vent vs. hot take

**Type:** Short negative judgment about a star player after a loss.

**Example:** "Embiid choked again, he always disappears in the 4th."

**Decision rule:** Anchored to tonight's specific game → `reaction`. Generalized recurring claim without a specific game anchor → `hot_take`.

### Edge case 3: Sarcastic analysis

**Type:** Post structured like analysis but clearly sarcastic or ironic.

**Example:** "Sure, the Lakers are definitely a championship contender — they've won 3 of their last 11 and the 'defense' ranks 29th."

**Decision rule:** If the rhetorical structure is primarily mockery/reaction to a moment, not a genuine attempt to persuade with evidence → `reaction`. If the sarcasm still builds a substantive statistical case meant to convince → `analysis`.

**Document during annotation:** Any genuinely ambiguous post gets a `notes` column entry explaining which labels were considered and which rule decided it.

---

## Data Collection Plan

### Source

- **Primary:** PullPush archive API (`api.pullpush.io`) for public r/nba submissions and comments — no Reddit API key required.
- **Mix:** ~60% top-level post titles/bodies from game threads, trade posts, and discussion threads; ~40% highly-upvoted comments from those threads (comments often show the reaction/hot_take spectrum more clearly).
- **Time window:** Posts from the 2024–25 and 2025–26 NBA seasons to keep language current.
- **Exclusions:** Posts under 20 characters, pure links with no text, bot comments, and `[deleted]`/`[removed]` content.

### Target distribution (200+ examples)

| Label      | Target count | Target % |
|------------|-------------|----------|
| analysis   | 70          | ~35%     |
| hot_take   | 70          | ~35%     |
| reaction   | 70          | ~35%     |

**Minimum:** 200 total. **Stretch:** 250 for more buffer after train/val/test split.

### If a label is underrepresented after 200 examples

1. Run targeted collection: search r/nba for threads likely to contain that label (e.g., "film breakdown" or "advanced stats" flairs for `analysis`; postgame threads for `reaction`; "unpopular opinion" or controversial trade posts for `hot_take`).
2. Collect 20–30 additional examples for the underrepresented label before finalizing the CSV.
3. Do **not** relabel borderline posts to artificially balance — only add genuinely new examples.

### Labeling process

1. Collect ~250 raw posts into `data/raw_posts.csv` (text only, no labels).
2. Read each post fully; assign one label using definitions above.
3. Add `notes` for any post that took >30 seconds to decide.
4. Review label counts; collect more if any label >70% or <15%.
5. Save final file as `data/labeled_posts.csv` with columns: `text`, `label`, `notes`.

### Difficult examples to document (fill in during annotation)

| # | Text (truncated) | Labels considered | Decision | Why |
|---|------------------|-------------------|----------|-----|
| 1 | "Celtics should have won the chip this year. If they were healthy they would have." | hot_take / analysis | hot_take | Asserts counterfactual without evidence |
| 2 | "Nikola Jokic on what he'll do this offseason: '...a lot of beer probably'" | hot_take / reaction | hot_take (A) / reaction (B) | Quote vs moment — IAA disagreement |
| 3 | "OKC was 19 games better than the Wolves. (Thunder in 5)." | reaction / hot_take | reaction | Stat props meme, not argument |

---

## Evaluation Metrics

**Why accuracy alone is insufficient:** With ~35% per class, a model could achieve ~35% accuracy by always guessing the majority class on an imbalanced subset. We need per-class visibility.

| Metric | Purpose for this task |
|--------|----------------------|
| **Overall accuracy** | Single headline number for baseline vs. fine-tuned comparison |
| **Per-class F1** | Primary metric — balances precision/recall for each label; reveals which boundary (e.g., analysis↔hot_take) the model fails on |
| **Per-class recall** | Shows if the model misses entire categories (e.g., never predicts `analysis`) |
| **Confusion matrix** | Directional errors — e.g., analysis→hot_take tells us the model treats stats as insufficient for "analysis" |
| **Baseline parse rate** | For Groq zero-shot: % of responses that map cleanly to a label (target >90%) |

**Primary success signal:** Fine-tuned model beats Groq baseline on macro-F1 by ≥10 percentage points.

---

## Definition of Success

| Criterion | Threshold | Rationale |
|-----------|-----------|-----------|
| Fine-tuned macro-F1 | ≥ 0.55 on test set | Subjective 3-class task with 200 examples; above random (0.33) and meaningfully useful |
| Beat baseline | Fine-tuned macro-F1 ≥ baseline + 0.10 | Proves fine-tuning added value beyond a general LLM |
| No class collapse | Each class F1 ≥ 0.40 | Model must learn all three boundaries, not just predict `reaction` for everything |
| Parseable baseline | ≥ 90% of Groq responses parse to a valid label | Ensures fair comparison |

**"Good enough" for a real community tool:** Macro-F1 ≥ 0.65 with no class below 0.50 — would be useful as a triage/ranking signal but not as sole moderation authority.

**Acceptable for this project:** Hitting the table above with honest failure analysis, even if absolute numbers are modest.

---

## Stretch Features (all 4 completed)

### 1. Inter-annotator reliability (+1)

**Method:** 35 posts sampled (seed=42) from `labeled_posts.csv`. Annotator A = primary heuristic + manual overrides. Annotator B = independent careful second-pass review. Stored in `data/iaa_second_labels.csv`.

| Metric | Result |
|--------|--------|
| N | 35 |
| Percent agreement | 85.7% (30/35) |
| Cohen's κ | 0.779 |

**Disagreement analysis:** 5 posts disagreed, clustered around three themes:
1. **Quotes vs. reactions** — Jokic beer quote: A called hot_take (personality assertion), B called reaction (postgame moment).
2. **Engagement prompts** — "Who are you rooting for?" framed as analysis by A (substantive playoff context) but reaction by B (community prompt, no argument).
3. **Opinion framing** — Rondo GOAT meme and Stern/Shaq foul rant split across reaction/hot_take/analysis depending on whether annotator weighted tone vs. claim structure.

### 2. Confidence calibration (+1)

**Method:** Bucket fine-tuned model softmax max-probability on test set; compare to correctness per bin.

| Bin | N | Accuracy |
|-----|---|----------|
| 0–40% | 16 | 87.5% |
| 40–55% | 7 | 57.1% |
| 55–70% | 8 | 75.0% |
| 70–85% | 1 | 100% |

**Finding:** Confidence is **not monotonic** with accuracy — the model is underconfident on many correct predictions (87.5% accuracy in the lowest bin). The 40–55% band is the danger zone (57% accuracy), suggesting mid-confidence scores do signal genuine ambiguity on this subjective task.

**Artifact:** `calibration.png`, `evaluation_results.json` → `confidence_calibration`

### 3. Error pattern analysis (+1)

**Method:** Examined all 7 test-set errors; used Cursor to surface patterns, then manually verified against confusion matrix.

| Pair | Count |
|------|-------|
| hot_take → analysis | 3 |
| reaction → hot_take | 3 |
| reaction → analysis | 1 |

**Primary pattern:** Model treats **player mentions + any numeric content** as analysis, even when the post is an assertive opinion (hot_take) or in-the-moment vent (reaction).

**Secondary pattern:** Reaction posts with **comparative language** ("not even CLOSE to McDaniels") get pulled toward hot_take.

**Evidence posts:** See `evaluation_results.json` → `error_patterns.evidence_examples`

### 4. Deployed interface (+1)

**Implementation:** `app.py` — Streamlit UI loading fine-tuned DistilBERT from `models/distilbert-takemeter/`.

**Features:**
- Text input for any new post
- Predicted label with color-coded display
- Confidence score and per-class probability bars
- Built-in example selector for demo

**Run:**
```bash
pip install -r requirements.txt
python scripts/run_pipeline.py   # if models/ not present
streamlit run app.py
```

**CLI demo:** `python scripts/demo.py` — prints 5 classifications with correct/incorrect markers for video recording.

---

## AI Tool Plan (executed)

### 1. Label stress-testing (before annotation)

**Tool:** Claude / Cursor  
**Action:** Provide label definitions and edge cases; ask for 10 posts sitting on the analysis↔hot_take boundary.  
**Success criteria:** I can classify ≥8/10 cleanly using my decision rules. If not, tighten definitions before annotating.  
**Status:** Completed — 8/10 classified cleanly; added explicit one-stat→hot_take rule.

### 2. Annotation assistance

**Decision:** Rule-based heuristic + 6 manual overrides (Groq/xAI unavailable).

### 3. Failure analysis (after fine-tuning)

**Status:** Completed — confirmed hot_take→analysis stat-density proxy pattern.

---

## Hyperparameter Plan (for Colab notebook)

| Parameter | Planned value | Rationale |
|-----------|---------------|-----------|
| Base model | `distilbert-base-uncased` | Spec default; fast on T4 |
| Epochs | 3 (default) | 200 examples — more risks overfitting |
| Learning rate | 2e-5 (default) | Standard for BERT-family fine-tuning |
| Batch size | 16 (default) | Fits T4 memory |
| **Key decision to revisit** | If val loss rises while train loss falls → reduce to 2 epochs or add early stopping | Small dataset overfitting signal |

---

## Spec Reflection (draft — finalize in README)

- **How spec helped:** Forced label design before code; the "read 30–40 posts first" checkpoint prevented vague good/bad labels.
- **Potential divergence:** May collect slightly more comments than posts if game-thread reactions are easier to find than standalone analysis posts.
