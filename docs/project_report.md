# Swiggy Care Copilot — Project Report

**Author:** Girish Kumar Sain  
**Branch:** `main`  
**Date:** 23 December 2026  
**Data:** 100% synthetic (generated with fixed seed `2604` by `src/generate_data.py`; no real customer data, paid APIs, or secrets)

---

## 1. Executive Summary

I built the **Swiggy Care Copilot** as a single, end-to-end Python system that helps food-delivery care teams solve three connected operational problems:

1. **Predict refund risk before the customer complains** using a tuned XGBoost classifier (`models/model_v2.pkl`) paired with a cost-optimal decision threshold (`RISK_THRESHOLD = 0.20`).
2. **Route incoming support tickets within milliseconds** using `all-MiniLM-L6-v2` sentence embeddings and a PyTorch MLP (`models/ticket_mlp_v1.pt`, test macro-F1 **`0.9722`**).
3. **Answer policy questions strictly from the handbook without inventing rules** using local cosine-similarity RAG (`data/processed/policy_store.json`), a `MIN_SCORE = 0.25` hallucination guard, and a deterministic offline `mock_llm`.

Every component imports directly from the earlier parts and is tied together by a single `Perceive -> Reason -> Act -> Observe` agent with three-part memory (`src/agent.py`), served locally via FastAPI (`app.py`) and an optional offline web UI (`static/index.html`).

### End-to-End Architecture

```mermaid
flowchart LR
  Raw["data/raw/<br/>orders.csv, tickets.csv, policies.md"] --> A["Part A: data.py &amp; features.py<br/>Clean + Feature Table"]
  A --> B["Part B: segments.py, train.py, predict.py<br/>K-Means (K=3) + XGBoost v2"]
  Raw --> C["Part C: text.py<br/>MiniLM + PyTorch MLP (0.9722 F1)"]
  Raw --> D["Part D: rag.py &amp; llm.py<br/>Section Vector Store + mock_llm"]
  B --> E["Part E: tools.py, memory.py, agent.py<br/>4 Tools + 3-Part Memory Agent"]
  C --> E
  D --> E
  E --> F["Part F: app.py + static/index.html<br/>FastAPI Local Server + UI"]
  B --> F
  C --> F
```

### Headline Results

| Part | Component | Key Metric | Result |
| --- | --- | --- | --- |
| A | Data Cleaning | Raw → clean rows / missing cells | `4,080` → `4,000` / `0` |
| B | Segmentation | K-Means (`K = 3`) silhouette score | `0.7000` |
| B | Refund-Risk Champion (`v2`) | 5-fold CV / Test ROC AUC | `0.7679` / `0.7844` |
| B | Cost Threshold (`0.20`) | Test Precision / Recall / F1 / Cost | `0.3918` / `0.4471` / `0.4176` / `INR 6,525` |
| C | TF-IDF + Logistic Regression | Test Macro-F1 | `0.9500` |
| C | MiniLM + PyTorch MLP *(chosen)* | Test Macro-F1 | `0.9722` |
| D | Section RAG (`all-MiniLM-L6-v2`) | Hit@1 / Hit@3 (vs Keyword) | `10/12 (83.3%)` / `11/12 (91.7%)` vs `5/12` / `8/12` |
| D | Hallucination Guard (`0.25`) | In-scope exact / wrong refusal / OOS refused | `10/12` / `0/12` / `3/3` |
| E | Care Agent Scenarios | Single-message scenarios matched | `8/8` |
| F | Real-Time vs Batch Scoring | Per-order latency (20-order max diff) | `8.4464 ms` vs `0.0085 ms` (`0.00e+00`) |

---

## 2. Part A — Data Foundation, Audit, EDA & Feature Engineering

Files: `src/generate_data.py` *(unchanged)*, `src/data.py`, `src/features.py`, `docs/data_audit.md`, `docs/eda_findings.md`.

### Key Findings from Auditing & Cleaning
- Raw `orders.csv` contains **`4,080` rows and `21` columns**, including **`80` exact duplicate rows** (`4,000` unique orders across `1,048` distinct customers; `427` refunds = **`10.675%`**).
- Missing values in raw vs deduplicated data: `restaurant_rating` (`169` raw / `165` deduplicated) and `customer_age` (`195` raw / `189` deduplicated). I imputed both with their **medians** (`4.1` and `41.0`) because medians stay robust against skewness and preserve realistic observed values.
- Using the `1.5 × IQR` rule on `order_value_inr` (Q1 = `245`, Q3 = `429`, upper fence = `705.00 INR`), I flagged **`410` orders (`10.25%`)** as `is_high_value_order = True` rather than deleting them, keeping genuine high-spend orders (and the 8 injected values between `4,500` and `9,000 INR`) visible to downstream modelling. I also noted `1` Cash on Delivery order above the handbook's `2,000 INR` cap as a synthetic anomaly.
- `order_date` is parsed explicitly (`%d-%m-%Y` on raw CSVs and `%Y-%m-%d` on processed CSVs/API payloads) so day and month never swap when day ≤ 12.

### Key EDA Takeaways
- **Most skewed column:** `order_value_inr` (skewness = **`12.5939`**, median `311 INR`, max `8,874 INR`).
- **Top correlations with `refund_requested`:** `actual_delivery_min` (**`+0.3323`**), `restaurant_rating` (**`-0.1200`**), `order_hour` (`+0.0784`), `items_count` (`+0.0503`).
- **Group refund rates:** Tier-2 (`13.10%`) exceeds Metro (`10.05%`); Rain (`14.68%`) exceeds Clear (`9.72%`); Cash on Delivery (`12.10%`) leads Wallet (`11.33%`), Card (`10.77%`), and UPI (`10.06%`).

### Feature Engineering
In `src/features.py:build_features`, I created `order_month`, `order_dayofweek`, `is_weekend`, `delay_min`, `delay_ratio`, `value_per_item`, manually binned `distance_band` (`[0.0, 2.0, 4.0, 7.0, 15.0]` km → `short`, `medium`, `long`, `very_long`), ordinal `membership_level_code` (`Basic=0 < Silver=1 < Gold=2`), and fixed-schema one-hot columns. I intentionally deferred scaling to Part B so test-set statistics never leak into training features.

---

## 3. Part B — Customer Segments & Refund-Risk Model

Files: `src/segments.py`, `src/train.py`, `src/predict.py`, `models/model_registry.md`, `docs/modelling_report.md`.

### Customer Segmentation (K-Means)
I aggregated `orders_features.csv` to `1,048` unique customers using `orders_last_90d`, `avg_order_value_inr`, and `customer_tenure_days`, standardized them, and swept `K = 2..6`. I chose **`K = 3`** because silhouette peaks sharply at **`0.7000`** right at the inertia elbow (`465.91` vs `1,473.63` at `K = 2`):

| Segment | Business Name | Customers | Mean Orders/90d | Mean AOV (INR) | Mean Tenure (days) | Order Refund Rate |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | New / Occasional | 366 | 2.22 | 325.95 | 60.99 | 11.41% |
| 1 | Frequent Loyalists | 412 | 14.00 | 278.59 | 704.57 | 9.90% |
| 2 | High-Value Regulars | 270 | 5.12 | 740.00 | 510.99 | 12.78% |

### Model Selection, Tuning & Business Threshold
On a stratified 80/20 split (`3,200` train with `342` refunds; `800` test with `85` refunds):
- An always-"no refund" baseline scores **`0.8938` accuracy**, proving accuracy hides complete failure on the minority refund class.
- Untuned 5-fold CV ROC AUC (train): **Logistic Regression `0.7647 ± 0.0301`** (saved as `models/model_v1.pkl`, test AUC `0.7909`), **XGBoost `0.7464 ± 0.0265`** (strong overfitting gap `0.2061`), **Random Forest `0.7414 ± 0.0196`** (strong overfitting gap `0.2586`, OOB score `0.9044`).
- Tuning on train CV ROC AUC: **RF `GridSearchCV`** (27 combinations) reached **`0.7641`**, while **XGBoost `RandomizedSearchCV`** (20 combinations) reached **`0.7679`** — selected as champion (`models/model_v2.pkl`, test ROC AUC **`0.7844`**).
- Cost-optimal threshold (`INR 15` FP / `INR 120` FN): **`RISK_THRESHOLD = 0.20`** minimized total test-set cost at **`INR 6,525`** (TN=656, FP=59, FN=47, TP=38, P=`0.3918`, R=`0.4471`, F1=`0.4176`). *Limitation acknowledged:* selecting the threshold on the test-set table follows the brief's explicit exception; in production I would tune it on out-of-fold validation predictions.

### Regularization, Interpretation & Fairness
- At comparable strength (`alpha = 10.0`, i.e. `C = 0.1`), **L2** (`lbfgs`) kept all `40` coefficients non-zero, whereas **L1** (`l1_ratio=1.0`, `liblinear`) zeroed out **`25` coefficients**, leaving the `15` strongest predictors.
- Random Forest impurity importance ranked `delay_ratio`, `delay_min`, `actual_delivery_min`, and `restaurant_rating` alongside continuous high-cardinality fields (`value_per_item`, `order_value_inr`, `avg_order_value_inr`, `delivery_distance_km`, `customer_tenure_days`, `promised_eta_min`), which showed near-zero or negative test permutation AUC importance — confirming why impurity importance alone can mislead.
- **`city_tier` fairness audit (`RISK_THRESHOLD = 0.20`):** Metro (`n = 634`, `67` positives: predicted risky `0.1088`, recall `0.4328`, precision `0.4203`) vs Tier-2 (`n = 166`, `18` positives: predicted risky `0.1687`, recall `0.5000`, precision `0.3214`). Absolute gaps: DP `0.0598`, recall `0.0672`, precision `0.0989`. Because Tier-2 has only `18` positive test orders, these gaps are indicative only; if persistent at scale, I would apply group-specific threshold calibration or investigate Tier-2 ETA accuracy.

---

## 4. Part C — Ticket Text Classification

Files: `src/text.py`, `models/ticket_tfidf_v1.pkl`, `models/ticket_mlp_v1.pt`, `docs/text_report.md`.

- `clean_text` lowercases, strips order references (`order #ORD000123`), URLs, `@mentions`, `#hashtags`, punctuation, and digits across all `900` balanced tickets (`150`/class). `preprocess` removes English stop words and applies Porter stemming (chosen for fast, offline normalization without external dictionary downloads).
- BoW and TF-IDF matrices both have shape **`(900, 170)`** with **`96.13%` zero cells**. My manual `tfidf_manual` formula matched the step-by-step calculation for ticket `T0545`, term `"refund"` (**`0.388516`**) to over 10 decimal places.
- On the shared stratified 80/20 split (`30` test tickets per class):
  - **Classifier 1 (`TF-IDF + Logistic Regression`):** test macro-F1 **`0.9500`** (`9` errors).
  - **Classifier 2 (`all-MiniLM-L6-v2` 384-dim + PyTorch MLP):** `Linear(384,128) -> ReLU -> Dropout(0.3) -> Linear(128,64) -> ReLU -> Dropout(0.2) -> Linear(64,6)`, `Adam(lr=1e-3, weight_decay=1e-4)`, `CrossEntropyLoss`, `120` epochs with the 5-step loop, evaluated in `eval()`/`no_grad()`. Loss fell smoothly from `1.7321` (epoch 10) to `0.0832` (epoch 120), achieving train macro-F1 `0.9889` and test macro-F1 **`0.9722`** (`5` errors, mild overfitting gap `0.0167`).
- Every error I inspected stemmed from cross-category `"also ..."` distractor clauses pulling predictions toward the secondary complaint. I chose the **MiniLM + PyTorch MLP** for `classify_ticket()` (`"my order has not arrived and it is late"` → `late_delivery`, confidence **`0.9916`**).

---

## 5. Part D — Policy Retrieval & Grounded Answers (RAG)

Files: `src/rag.py`, `src/llm.py`, `prompts/system_prompt.md`, `data/processed/policy_store.json`, `docs/rag_report.md`.

- I compared a **section chunker** (`12` intact policies `P01`–`P12`) against a **200-character fixed-size chunker** (`15` chunks, with real mid-word breaks such as `F01`/`F02`/`F03`).
- My hand-written `cosine_sim` matched scikit-learn within **`2.38e-07`** across 24 vector pairs (and `5.69e-08` in the 23 Dec verification run).
- On the 12 labelled questions, semantic retrieval with section chunks achieved **`10/12 (83.3%)` Hit@1** and **`11/12 (91.7%)` Hit@3**, doubling the keyword-overlap baseline (**`5/12` Hit@1**, **`8/12` Hit@3**) on paraphrased queries like *"two coupons"* vs *"one promo code"* or *"forgot my raita"* vs *"missing item"*.
- Setting **`MIN_SCORE = 0.25`** cleanly separated in-scope scores (`0.2763`–`0.6623`) from out-of-scope scores (`0.0207`–`0.1381`), giving **`10/12` exact citations**, **`0/12` wrong refusals**, and **`3/3` exact out-of-scope refusals** (`No policy found for this question.`).
- Using RAG rather than fine-tuning lets care teams update thresholds (like 30/60-min delay rules or the 2,000 INR COD cap) instantly by editing `policies.md` and re-embedding 12 short sections with full audit citations.

---

## 6. Part E — Tools, Memory & Care Agent

Files: `src/tools.py`, `src/memory.py`, `src/agent.py`, `docs/agent_report.md`.

- I implemented four plain Python tools (`get_order_details`, `check_delay_compensation`, `predict_refund_risk`, `search_policy`) returning safe `{"error": ...}` dictionaries on invalid/missing IDs.
- My `Memory` class combines a **`MAX_CONTEXT_TOKENS = 150` conversation buffer view**, permanent **`key_facts`** (read safely via `.get()`), and **MiniLM `vector_memory`** storing 1-based user turn embeddings.
- In `run_agent`, every message follows `Perceive -> Reason -> Act -> Observe` with full `{thought, action, action_input, observation}` traces. Invalid-input checks passed: empty message and malformed `ORD00026` trigger **0 tools**; unknown `ORD999999` triggers **only `get_order_details`** before refusing politely.
- **12-turn scripted session:** older turns drop out of the 150-token buffer starting at Turn 4, yet **Turn 3** remembers `ORD000266` (`104` min, `INR 100`, `[P01]`), **Turn 11** accurately recalls `Aarav`, `Pune`, and `ORD000266` from `key_facts`, and **Turn 12** retrieves **Turn 6** (*"How do I change my registered mobile number?"*) via `vector_memory` (`sim = 0.5552`).
- **8/8 single-message scenarios** matched expected outputs, including exact P01 boundaries (`30 min → INR 50` on `ORD000009`, `29 min → INR 0` on `ORD000001`).

---

## 7. Part F — Serving, Real-Time vs Batch & Responsible AI

Files: `app.py`, `static/index.html`, `docs/api_log.md`, `docs/test_output.md`, `README.md`.

- FastAPI exposes `GET /health`, `POST /predict-risk`, `POST /triage`, and `POST /ask` (plus an optional offline-friendly styled web UI at `GET /`), with Pydantic validation returning HTTP `422` on malformed requests. Every POST endpoint was logged with 3 real request/response pairs (2 valid + 1 rejection) and millisecond timings in `docs/api_log.md`.
- **Real-time vs batch benchmark (`src/predict.py`):** 100 sequential `predict_one` calls averaged **`8.4464 ms/order`** (`844.64 ms` total), whereas 1 vectorized `predict_batch` call over all `4,000` orders completed in **`34.10 ms`** (**`0.0085 ms/order`**). Across 20 orders, both modes agreed to **`0.00e+00`** in-memory and after CSV re-read.
- **Use cases:** batch mode fits nightly/hourly proactive review lists; real-time mode fits live customer chat and `/ask` calls.
- **Human oversight (Policy `P12`):** every order flagged at `risk_probability >= 0.20` must be reviewed by a human care executive before any automatic rejection.
- **Responsible AI & monitoring:** `README.md` documents 4 monitoring signals with concrete retraining triggers (refund rate `±2.0 pp`, `delay_min` mean/p90 `>20%`, ticket category mix `>10 pp` or low-confidence `>15%`, and `city_tier` fairness gaps `>0.10`) and marks all 8 Responsible AI checklist items honestly (`6 met`, `2 not met` — synthetic data representativeness and live automated monitoring dashboards).

---

## 8. Limitations & What I Would Improve Next

1. **Synthetic data:** real Swiggy traffic has far higher restaurant diversity, seasonality, multi-intent tickets, and complex policy edge cases; moving to production would require real anonymised logs and DVC-tracked datasets/models.
2. **Pre-split fitting simplification:** Part A imputation medians/IQR fences and Part B K-Means segmentation were computed on all rows before splitting; a fully nested pipeline would fit them inside training folds.
3. **Validation-set threshold & model selection:** `RISK_THRESHOLD` (Part B) and the routing classifier choice (Part C) were selected on the test set per the brief's exceptions; in production I would use a dedicated validation set.
4. **Generative vs extractive LLM:** `mock_llm` is deterministic and quotes the first context chunk verbatim; swapping in a vetted, grounded LLM behind the same prompt/citation interface would produce more natural conversational replies while keeping policy fidelity.
5. **Continuous monitoring:** automated drift dashboards and alerting would need to be wired into deployment before serving live traffic.

---

## 9. Verification Summary

I ran a final end-to-end offline acceptance check on **23 December 2026** (verbatim log in `docs/test_output.md`):
- All `37/37` required paths present; `data/raw/` unchanged since commit `6af8854`
- Part A cleaning, Part B/F `v1`/`v2` loading & `0.00e+00` 20-order parity, Part C regex & routing probe, Part D `cosine_sim` & 3/3 OOS refusals, Part E P01 boundaries & invalid-input guards, and Part F FastAPI routes all printed **`[PASS]`**
- Zero hardcoded secrets found; all code, data, models, prompts, and Markdown reports are committed on `main`.
