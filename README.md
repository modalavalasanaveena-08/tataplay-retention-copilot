# Tata Play Subscriber Retention & Support Copilot

## Overview
End-to-end Subscriber Retention & Support Copilot built on synthetic Tata Play data (INR):
- **Part A (`sql/queries.sql`, `data/clean/`, `data/tataplay.db`)**: Audited raw exports, cleaned subscribers (2,400) and recharges (12,985) without imputing missing values, loaded into SQLite, and executed analytical SQL queries Q1–Q4.
- **Part B (`features.py`, `outputs/churn_model.joblib`, `outputs/test_scores.csv`)**: Leakage-free 3-way stratified split (1,440 / 480 / 480), leakage proof, 5-fold GridSearchCV, cost-optimal threshold (`1200*FN + 300*FP`), and persisted churn pipeline.
- **Part C (`outputs/segments.csv`, `outputs/retention_priority.csv`)**: K-means clustering (`K=4`), Ridge/Lasso spend models, and top-15 test subscribers ranked by `churn_probability * predicted_next_recharge_inr`.
- **Part D (`llm_client.py`, `copilot.py`, `outputs/ticket_classification.csv`, `outputs/ticket_extractions.jsonl`, `outputs/rag_eval.csv`, `outputs/retention_briefs.jsonl`)**: Reliable API wrapper with 429 retry and `LLM_MODE=live` switch, few-shot classification, Pydantic extraction with retries, ChromaDB RAG, and grounded retention briefs.

## Reproduce
1. `python -m venv .venv` and activate it.
2. `pip install -r requirements.txt`
3. `python generate_data.py`
4. Run the notebook / pipeline scripts to produce `data/clean/`, `data/tataplay.db`, and `outputs/`.
5. `python llm_client.py`
6. `python copilot.py`

## Part A
- **Subscribers audit**: 2,415 rows, 15 exact duplicates, 2,400 distinct IDs, 99 blank age, 6 impossible ages, 116 blank payment_mode, 22 raw city spellings, 6 raw auto_renew spellings.
- **Recharges audit**: 13,055 rows, 60 exact duplicates, 366 non-numeric amounts, 10 orphan rows.
- **Clean counts**: 2,400 subscribers (514 churned, 21.42%), 12,985 recharges (364 amounts rebuilt, INR 6,457,573 successful total). No missing values imputed in Part A to avoid data leakage.
- **SQL Q1–Q4**: Q2 found 76 subscribers with no successful recharge (68 with `tenure_months = 0`); Q3 used `ROW_NUMBER()` for unique top spender per city; Q4 running total for `TP00010` ended at INR 2,490.

## Part B
- **Split**: 1,440 train / 480 val / 480 test (308 / 103 / 103 churners).
- **Leakage check**: `closure_request_logged` and `next_cycle_recharge_inr` excluded; 31 transformed features, learned train median age `38.0`.
- **Model selection**: Cost-optimal threshold chosen on validation and evaluated once on test; persisted to `outputs/churn_model.joblib` and scored to `outputs/test_scores.csv`.

## Part C
- **K-Means (`K=4`)**: Clusters `593 / 543 / 480 / 784` (`Budget Casual`, `Loyal Mid-Tier`, `Premium`, `At-Risk`); new subscriber `(4m, 15h, INR 520)` assigned to `At-Risk` (distance `0.153`).
- **Spend & Revenue at Risk**: Collinearity (`|r| > 0.9`) handled with Ridge/Lasso; top-15 test subscribers saved to `outputs/retention_priority.csv`.

## Part D
- **LLM Client**: Verified 401/404 fast-fail, `max_tokens=3` truncation warning, stateless history, and 3 recovered 429 retries across 30 calls (33 `post()` calls).
- **Tickets**: Weak `0/146`, Zero-shot `146` valid, Few-shot `146` valid; Extraction `118` first-attempt OK, `28` retry OK, `4` manual_review (`31` `wants_refund=True`, `75` null `subscriber_id`).
- **RAG & Copilot**: 13 chunks (`400/60`) in ChromaDB cosine collection (`all-MiniLM-L6-v2`); all 15 retention briefs Pydantic-validated in `outputs/retention_briefs.jsonl`.

## Limitations and Next Steps
1. Synthetic data rather than real production subscriber logs.
2. Single observation window (`2026-03-31`); requires multi-month out-of-time validation.
3. Deterministic `mock_llm.py` instead of a live hosted model (`LLM_MODE=live`).
4. Priority list built on holdout test subscribers for demonstration rather than live active accounts.
5. Narrow RAG rejection margin (~0.03) between answerable and unanswerable queries.
