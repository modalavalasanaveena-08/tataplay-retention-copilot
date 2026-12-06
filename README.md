# Tata Play Subscriber Retention & Support Copilot

## Overview

This repository implements an end-to-end **Subscriber Retention & Support Copilot** for synthetic Tata Play satellite TV and broadband data (all monetary values in INR; observation window ends **2026-03-31**, churn measured in **April 2026**). It connects four components:

- **Part A (`part_a_foundation.py`, `sql/queries.sql`)**: Audits raw CSV exports, cleans subscriber and recharge records without imputing missing values, stores them in SQLite (`data/tataplay.db`), and runs analytical SQL queries.
- **Part B (`part_b_churn.py`, `features.py`)**: Builds leakage-free churn prediction pipelines (`LogisticRegression`, `DecisionTreeClassifier`, `RandomForestClassifier`), tunes with 5-fold `GridSearchCV`, selects a cost-optimal alert threshold on validation, and persists `outputs/churn_model.joblib` and `outputs/test_scores.csv`.
- **Part C (`part_c_segments_spend.py`)**: Clusters subscribers with K-means (`outputs/segments.csv`), models next-cycle spend with `LinearRegression`, `Ridge`, and `Lasso`, and ranks the top 15 test subscribers by revenue at risk (`outputs/retention_priority.csv`).
- **Part D (`llm_client.py`, `part_d_tickets.py`, `part_d_rag.py`, `copilot.py`)**: Wraps `mock_llm.py` with 429 retry and a `LLM_MODE=live` switch, classifies and extracts structured ticket records with LangChain + Pydantic, builds a ChromaDB policy RAG assistant, and generates grounded retention briefs (`outputs/retention_briefs.jsonl`).

## Reproduce

Run these numbered commands from the repository root using **Python 3.11** (or 3.12):

1. `python -m venv .venv`
2. Activate the virtual environment (`.venv\Scripts\Activate.ps1` on Windows PowerShell, or `source .venv/bin/activate` on macOS/Linux).
3. `pip install -r requirements.txt`
4. `python generate_data.py`
5. `python part_a_foundation.py`
6. `python part_b_churn.py`
7. `python part_c_segments_spend.py`
8. `python llm_client.py`
9. `python part_d_tickets.py`
10. `python part_d_rag.py`
11. `python copilot.py`

### Live Endpoint Mode (`LLM_MODE=live`)
By default, `llm_client.py` routes calls to `mock_llm.post` offline with no API key or network needed. To point the same client at a hosted OpenRouter-compatible endpoint, set `LLM_MODE=live`, `LLM_API_KEY=<your_key>`, and optionally `LLM_BASE_URL` in a local `.env` file (listed in `.gitignore` and never committed).

### Library Versions Used
`pandas==3.1.1`, `numpy==2.4.0`, `scikit-learn==1.9.1`, `pydantic==2.14.4`, `langchain-core==1.8.4`, `chromadb==1.5.9`, `sentence-transformers==6.3.0`, `joblib==1.6.0`, `requests==2.32.3` (reproduced in Google Colab with `all-MiniLM-L6-v2`).

## Part A

### Raw Data Audit
- **`subscribers.csv`**: `(2415, 17)` — 15 exact duplicate rows, 2,400 distinct `subscriber_id`, 99 blank `age`, 6 `age` values outside 10–100, 116 blank `payment_mode`, 22 distinct raw `city` spellings, 6 distinct raw `auto_renew` spellings, 516 blank `next_cycle_recharge_inr`.
- **`recharges.csv`**: `(13055, 6)` — 60 exact duplicate rows, 12,995 distinct `recharge_id`, 366 `amount_inr` values that are not plain numbers, 6 distinct raw `status` spellings, 10 rows whose `subscriber_id` does not exist in `subscribers.csv`.

### Cleaning Rules & Counts (No Missing-Value Imputation)
Missing values are **intentionally preserved** in Part A so imputation happens strictly inside Part B's pipeline after the train/validation/test split, preventing test rows from influencing learned statistics.

- **Clean `subscribers.csv` (2,400 rows)**: Removed 15 duplicates; standardised `city` to 7 cities (Mumbai 524, Delhi 436, Chennai 391, Bengaluru 386, Hyderabad 262, Pune 245, Kolkata 156); mapped `auto_renew` to Yes/No (No 1,355, Yes 1,045); replaced 6 impossible `age` values with `NaN` (104 missing `age` and 114 missing `payment_mode` remain); 514 churned subscribers (21.42%).
- **Clean `recharges.csv` (12,985 rows)**: Removed 60 duplicates and 10 orphan rows; lower-cased `status` (`success` 11,442, `failed` 1,422, `pending` 121); rebuilt 364 non-numeric `amount_inr` values from `monthly_recharge_inr`; total successful recharge amount: **INR 6,457,573**.

### SQLite Query Results (`sql/queries.sql`)
- **Q1 — Revenue by plan (successful recharges)**:
  | Plan Name | Total Revenue (INR) | Avg Recharge (INR) | Subscribers |
  |---|---:|---:|---:|
  | Premium | 1,471,199 | 860.35 | 339 |
  | Standard | 1,323,622 | 492.60 | 559 |
  | Standard HD | 1,283,471 | 645.61 | 407 |
  | Premium Plus | 1,262,398 | 1,075.30 | 228 |
  | Basic | 782,554 | 326.61 | 493 |
  | Basic Lite | 334,329 | 224.83 | 298 |
  Confirmed with pandas `groupby` on `Premium`: sum `1,471,199`, avg `860.35`, subscribers `339`.
- **Q2 — Never successfully recharged**: **76** subscribers (68 with `tenure_months = 0`). An `INNER JOIN` would silently drop all 76 rows because they have no matching `success` row in `recharges`, whereas `LEFT JOIN ... WHERE r.recharge_id IS NULL` preserves them.
- **Q3 — Ranking within a city**: `RANK() = 1` counts per city: Bengaluru 10, Chennai 10, Delhi 5, Hyderabad 5, Kolkata 2, Mumbai 6, Pune 4. Kolkata first 4 rows: `TP00074` (6,876; 1/1/1), `TP00917` (6,876; 1/1/2), `TP00143` (6,582; 3/2/3), `TP01355` (6,582; 3/2/4). For "the top spender per city", `ROW_NUMBER()` guarantees exactly 1 winner per city, while `RANK()` and `DENSE_RANK()` return multiple tied rows.
- **Q4 — Running total for `TP00010`**: 5 rows (`2025-10-15` to `2026-03-13`), running total ends at **INR 2,490**.

## Part B

### Problem Framing & Split
| Question | Answer |
|---|---|
| Decision driven | Flag subscribers for proactive retention outreach before April 2026 |
| Who acts & how | Retention desk contacts flagged subscribers with policy-eligible offers instead of no action |
| Target column & type | `churned` (binary category: 1 = cancelled in April 2026, 0 = stayed) |
| Cost of wrong predictions | Missing a churner (FN) = **INR 1,200**; needless offer (FP) = **INR 300** |

- **Class balance & split**: 514 of 2,400 churned (21.42%); `recency_days` missing for 76 subscribers. Split: Train 1,440 (308 churners), Validation 480 (103 churners), Test 480 (103 churners). Train fits models/preprocessors, validation tunes hyperparameters and thresholds, and test is evaluated once at the end.
- **Leakage columns**: `closure_request_logged` and `next_cycle_recharge_inr` are recorded after `2026-03-31` and do not exist at prediction time. Including them inflates validation to ~0.983 accuracy / ~0.961 F1 vs. honest ~0.82 accuracy / ~0.51 F1; a leaky score is unusable in production.
- **Preprocessing**: `ColumnTransformer` inside `Pipeline` (fit on train only) yields 31 columns, learned median `age = 38.0`, and train mean `tenure_months = 22.65` (vs. full-data 22.46) with zero missing values remaining. No imputer, scaler, encoder, or threshold search ever saw test rows (order: train fit -> validation tune/threshold -> single test evaluation).

### Baselines, Overfitting & Tuning
- **Baselines**: Majority class ("stays") gets accuracy 0.785, F1 0. `LogisticRegression` gets val acc ~0.833, precision ~0.646, recall ~0.495, F1 ~0.560. Unrestricted `DecisionTreeClassifier` and default `RandomForestClassifier` both hit 1.000 train accuracy (val F1 ~0.46 and ~0.51). Sweeping `max_depth` 1–10 shows train accuracy rising from ~0.815 to ~0.957 while validation F1 peaks around depth 6 (~0.545) and drops to ~0.44 at depth 10—showing classic overfitting as greedy trees memorize training noise.
- **5-Fold `GridSearchCV`**: Tuned Logistic Regression (`C` in `[0.01, 0.1, 1, 10, 100]`, best `C=100`, CV F1 ~0.507, std ~0.035) and Random Forest (45 combos, 225 fits; best `max_depth=8, max_features=5, n_estimators=100`, CV F1 ~0.434, std ~0.060). Logistic Regression is more consistent across folds (lower std), making its performance more predictable on unseen data.
- **Cost-Optimal Threshold & Test Evaluation**: Picked validation-cheapest thresholds (`RandomForest` ~0.30, val cost ~INR 51,900; `LogisticRegression` ~0.20, val cost ~INR 56,400) and evaluated once on test (no-action cost = INR 123,600; 60% bar = INR 74,160; offer-everybody = INR 113,100). Selected Random Forest on lowest validation cost—exceeding the recall >= 0.55, F1 >= 0.50, and cost <= 60% bars while offering clear feature importances for retention-desk explainability.
- **Top Features & Persistence**: Top Random Forest features include `support_calls_90d` (~0.20), `recency_days` (~0.09), and `tenure_months` (~0.08); Logistic Regression signs: `support_calls_90d` positive (+1.07), `tenure_months` negative (-0.51), `n_failed_6m` positive (+0.21). Saved to `outputs/churn_model.joblib` (verified exact reload match) and scored 480 test rows to `outputs/test_scores.csv`.

## Part C

- **K-Means (`K = 4`)**: Standardised `tenure_months`, `hours_watched_per_week`, `monthly_recharge_inr` across 2,400 subscribers (`outputs/segments.csv`). Increasing `K` from 2 to 8 monotonically lowers inertia (`3728.2` at K=2 down to `1199.4` at K=8) because more centroids sit closer to points; `K=2` has the highest silhouette (`0.420`) only by splitting high vs. low spenders, so `K=4` (`2193.9` inertia / `0.340` silhouette) balances the elbow with 4 actionable segments: `593 / 543 / 480 / 784` (`Budget Casual`, `Loyal Mid-Tier`, `Premium` ~INR 942/mo & 11% churn, `At-Risk` ~6.3m tenure & 33% churn).
- **Hand Assignment**: New subscriber (`tenure=4, hours=15, monthly=520`) maps to **At-Risk** at Euclidean distance `0.153`, matching `kmeans.predict`.
- **Collinearity & Spend Model**: Viewing features are strongly collinear (`|r| > 0.9`: hours–HD 0.979, hours–sports 0.947, hours–channels 0.938, HD–sports 0.927, HD–channels 0.921). On non-churned subscribers (1,508 train / 378 test), OLS, Ridge (`alpha=0.01`), and Lasso (`alpha=0.1`) all reach test R² ~0.99 (MAE ~20, RMSE ~25). Lasso zeroes redundant correlated features (`tenure_months`, `hours_watched_per_week`, `channels_watched`) because one representative carries the same signal at lower L1 penalty. Across five 80% subsamples, `hours_watched_per_week` coefficient pop std (`ddof=0`) drops from ~1.95 (OLS) to ~0.90 (Ridge `alpha=30`), showing individual OLS coefficients are unstable under collinearity.
- **Revenue at Risk**: Top 15 test subscribers ranked by `churn_probability * predicted_next_recharge_inr` are saved in `outputs/retention_priority.csv` (at least 9 of 15 churned). This list is built from test-set subscribers whose outcome is already known, illustrating the prioritization method rather than a forward-looking evaluation.

## Part D

- **LLM Client (`llm_client.py`)**: Verified 401/404 fast-fail without retries, `max_tokens=3` truncation warning (`finish_reason='length'`), stateless history behavior ("What is my name?" alone vs. with earlier turn "My name is Asha."), and 3 recovered 429 retries across 30 calls (33 `post()` calls total).
- **Ticket Classification (`outputs/ticket_classification.csv`)**: On 146 readable tickets, weak prompt gave `0/146` valid labels; zero-shot gave `146` valid / `123` correct (`84.25%`); few-shot gave `146` valid / `142` correct (`97.26%`, 18 recovered 429s). All 4 remaining errors mention two intents (e.g. cancellation because of freezing, or reassuring no signal/no cancellation). Adding an explicit tie-breaking rule prioritizing the primary action verb would resolve them. Chain-of-thought prompting helps on multi-step reasoning or ambiguous multi-intent tickets, but is unnecessary overhead here for single-intent keyword triage.
- **Validated Extraction (`outputs/ticket_extractions.jsonl`)**: Verified Pydantic `TicketRecord` coercion (`"3"` -> `3`) and `ValidationError` on `urgency=9` and `category="refund"`. Across 150 tickets: `118` first-attempt OK, `28` retry OK, `4` `manual_review` (`...` unreadable tickets), `32` first-attempt failures (16 invalid JSON, 16 schema violations), `23` recovered 429s; among 146 valid records, `31` have `wants_refund=True` and `75` have `subscriber_id=null`.
- **Policy RAG (`outputs/rag_eval.csv`)**: `chunk_text(size=400, overlap=60)` produced 13 chunks (cancellation 2, plan change 3, recharge/refund 3, retention offers 3, technical support 2) stored in ChromaDB cosine collection (`all-MiniLM-L6-v2`). Retrieval hit `12/12` top-3 and `12/12` top-1 (vs. `9/12` keyword baseline) because embeddings match paraphrases ("top-up" <-> "recharge") where keywords miss. Answerable top-1 similarity ranged `0.334–0.637` (mean `0.51`), unanswerable `0.069, -0.047, 0.295, 0.304`; calibrated threshold `~0.32` (margin `~0.03`) yielded `12/12` grounded answers containing the expected fact and `4/4` unanswerable rejections (vs. ungrounded inventing "3 working days and INR 500"). With `size=200, overlap=30` (25 chunks), smaller slices split sentences across boundaries, reducing grounded accuracy (`8/12`).
- **Retention Copilot (`copilot.py`, `outputs/retention_briefs.jsonl`)**: Read SQLite facts, verified rescoring against `outputs/churn_model.joblib`, retrieved top-3 policy chunks, and Pydantic-validated all 15 retention briefs (`retention_offers_policy.txt` cited as `policy_source`, matching each subscriber's `risk_band`, `tenure_months`, and `n_failed_6m`).

## Limitations and Next Steps

1. **Synthetic data**: All subscriber, recharge, ticket, and policy records are deterministically generated; real Tata Play data will have noisier missingness and shifting behavior.
2. **Single observation window**: Trained on one snapshot (`2026-03-31`) and April 2026 churn label; out-of-time backtesting across multiple months is needed before production.
3. **Deterministic offline mock LLM**: `mock_llm.py` uses keyword/stem rules rather than a real language model; live phrasing will behave differently under `LLM_MODE=live`.
4. **Test-set-based priority list**: `outputs/retention_priority.csv` scores holdout test subscribers to illustrate prioritization rather than live unlabelled active accounts.
5. **Thin RAG rejection margin**: The gap between the lowest answerable and highest unanswerable similarity is ~0.03, so borderline queries can flip with different embedding builds.
