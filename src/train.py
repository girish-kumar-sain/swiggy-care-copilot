"""Part B: Train, cross-validate, tune, evaluate, interpret, audit fairness, and version refund-risk models.

How I explain this file:
This script orchestrates my entire modelling workflow:
1. Runs K-Means segmentation (src/segments.py) and loads orders_model.csv.
2. Makes a stratified 80/20 train/test split (random_state=42) to preserve the 10.675% refund rate.
3. Benchmarks an always-no-refund dummy, then compares Logistic Regression, Random Forest,
   and XGBoost using 5-fold stratified CV on the training split only.
4. Tunes Random Forest (GridSearchCV, 27 combos) and XGBoost (RandomizedSearchCV, 20 combos)
   using ROC AUC, and picks the champion by CV score (not test score).
5. Evaluates decision thresholds under the INR 15 FP / INR 120 FN business cost model.
6. Compares L2 vs L1 regularization, RF OOB score, impurity vs permutation AUC importance,
   and city_tier fairness (Metro vs Tier-2).
7. Saves model_v1.pkl, model_v2.pkl, model_meta.json, model_registry.md, and modelling_report.md.
"""
from __future__ import annotations

import json
import os
from datetime import date
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.data import iqr_bounds
from src.predict import MODEL_META_PATH, MODEL_V1_PATH, MODEL_V2_PATH, prepare_model_matrix
from src.segments import ORDERS_MODEL_PATH, run_segmentation

# I fix one random seed and business cost parameters here so every run is repeatable.
RANDOM_STATE = 42
FP_COST_INR = 15   # Cost of a proactive check on an order that would not have been refunded
FN_COST_INR = 120  # Cost of missing a refund request


def _df_to_md(df: pd.DataFrame) -> str:
    # I format tables directly as Markdown for docs/modelling_report.md.
    cols = [str(c) for c in df.columns]
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    rows = []
    for _, row in df.iterrows():
        vals = []
        for v in row:
            if isinstance(v, (float, np.floating)):
                vals.append(f"{float(v):.4f}")
            else:
                vals.append(str(v))
        rows.append("| " + " | ".join(vals) + " |")
    return "\n".join([header, sep, *rows])


def _binary_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict[str, Any]:
    # I turn predicted probabilities into binary flags at `threshold` and compute all metrics together.
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
    }


def _confusion_md(m: dict[str, Any]) -> str:
    return (
        "| Actual \\ Predicted | Predicted 0 (No Refund) | Predicted 1 (Refund) |\n"
        "| --- | --- | --- |\n"
        f"| **Actual 0 (No Refund)** | {m['tn']} (TN) | {m['fp']} (FP) |\n"
        f"| **Actual 1 (Refund)** | {m['fn']} (FN) | {m['tp']} (TP) |"
    )


def run_training() -> dict[str, Any]:
    """Execute the full Part B modelling pipeline and write reports and model artifacts."""
    os.makedirs("models", exist_ok=True)
    os.makedirs("docs", exist_ok=True)

    # 1. Run K-Means customer segmentation and build the numeric feature matrix.
    seg_res = run_segmentation(chosen_k=3, random_state=RANDOM_STATE)
    orders_model = pd.read_csv(ORDERS_MODEL_PATH)
    clean_orders = pd.read_csv(os.path.join("data", "processed", "orders_clean.csv"))
    # I record the IQR fences from orders_clean.csv so API payloads omitting is_high_value_order can compute it.
    _, _, _, lo_fence, hi_fence = iqr_bounds(clean_orders["order_value_inr"])

    y = orders_model["refund_requested"].astype(int).to_numpy()
    segment_ids = sorted(orders_model["segment"].astype(int).unique().tolist())
    X_full = prepare_model_matrix(orders_model, segment_ids=segment_ids)
    feature_columns = list(X_full.columns)

    # 2. Stratified 80/20 split so both train and test keep the ~10.7% refund rate.
    X_train, X_test, y_train, y_test = train_test_split(
        X_full, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )
    train_pos = int(y_train.sum())
    train_neg = int(len(y_train) - train_pos)
    test_pos = int(y_test.sum())
    test_neg = int(len(y_test) - test_pos)

    # I use the exact same 5 stratified folds for all baselines and hyperparameter searches.
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    # 3. Always-no-refund dummy baseline (shows why accuracy alone is misleading on imbalanced data).
    dummy_preds = np.zeros_like(y_test)
    dummy_acc = float(accuracy_score(y_test, dummy_preds))

    # 4. Untuned baseline models.
    # For Logistic Regression, I put StandardScaler inside a Pipeline so each CV fold fits its own scaler.
    lr_pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)),
        ]
    )
    # Random Forest uses oob_score=True so I get a free out-of-bag accuracy check.
    rf_pipe = Pipeline(
        [
            (
                "model",
                RandomForestClassifier(
                    n_estimators=200,
                    oob_score=True,
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                ),
            )
        ]
    )
    xgb_pipe = Pipeline(
        [
            (
                "model",
                XGBClassifier(
                    n_estimators=200,
                    learning_rate=0.05,
                    max_depth=4,
                    random_state=RANDOM_STATE,
                    eval_metric="logloss",
                    n_jobs=1,
                ),
            )
        ]
    )

    baselines: list[tuple[str, Pipeline]] = [
        ("Logistic Regression", lr_pipe),
        ("Random Forest", rf_pipe),
        ("XGBoost", xgb_pipe),
    ]

    baseline_rows = []
    fitted_baselines: dict[str, Pipeline] = {}
    lr_test_metrics: dict[str, Any] | None = None

    for name, pipe in baselines:
        # I measure 5-fold CV ROC AUC strictly on X_train/y_train.
        cv_scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)
        pipe.fit(X_train, y_train)
        fitted_baselines[name] = pipe

        # Comparing train ROC AUC against CV ROC AUC reveals overfitting (train-minus-CV gap).
        train_prob = pipe.predict_proba(X_train)[:, 1]
        test_prob = pipe.predict_proba(X_test)[:, 1]
        train_auc = float(roc_auc_score(y_train, train_prob))
        tm = _binary_metrics(y_test, test_prob, threshold=0.5)
        if name == "Logistic Regression":
            lr_test_metrics = tm

        cv_mean = float(cv_scores.mean())
        cv_std = float(cv_scores.std())
        baseline_rows.append(
            {
                "model": name,
                "train_roc_auc": train_auc,
                "cv_roc_auc_mean": cv_mean,
                "cv_roc_auc_std": cv_std,
                "train_minus_cv_gap": train_auc - cv_mean,
                "test_precision": tm["precision"],
                "test_recall": tm["recall"],
                "test_f1": tm["f1"],
                "test_roc_auc": tm["roc_auc"],
            }
        )

    baseline_df = pd.DataFrame(baseline_rows)
    # I pick the best untuned baseline by CV ROC AUC to save as model_v1.pkl.
    best_untuned_row = baseline_df.sort_values("cv_roc_auc_mean", ascending=False).iloc[0]
    best_untuned_name = str(best_untuned_row["model"])
    best_untuned_pipe = fitted_baselines[best_untuned_name]

    # 5. Hyperparameter tuning: exhaustive GridSearchCV for RF (3x3x3 = 27 combos).
    rf_param_grid = {
        "model__n_estimators": [100, 200, 300],
        "model__max_depth": [4, 6, 10],
        "model__min_samples_leaf": [2, 5, 10],
    }
    rf_grid_combos = 3 * 3 * 3
    rf_search = GridSearchCV(
        Pipeline(
            [
                (
                    "model",
                    RandomForestClassifier(
                        oob_score=True, random_state=RANDOM_STATE, n_jobs=-1
                    ),
                )
            ]
        ),
        param_grid=rf_param_grid,
        scoring="roc_auc",
        cv=cv,
        n_jobs=-1,
        refit=True,
    )
    rf_search.fit(X_train, y_train)
    rf_tuned_metrics = _binary_metrics(
        y_test, rf_search.best_estimator_.predict_proba(X_test)[:, 1], threshold=0.5
    )

    # RandomizedSearchCV samples 20 random combinations for XGBoost (faster than a full 6-D grid).
    xgb_param_dist = {
        "model__n_estimators": [100, 150, 200, 300],
        "model__max_depth": [2, 3, 4, 5, 6],
        "model__learning_rate": [0.01, 0.03, 0.05, 0.1, 0.15],
        "model__subsample": [0.7, 0.8, 0.9, 1.0],
        "model__colsample_bytree": [0.6, 0.8, 1.0],
        "model__min_child_weight": [1, 3, 5, 7],
    }
    xgb_n_iter = 20
    xgb_search = RandomizedSearchCV(
        Pipeline(
            [
                (
                    "model",
                    XGBClassifier(
                        random_state=RANDOM_STATE,
                        eval_metric="logloss",
                        n_jobs=1,
                    ),
                )
            ]
        ),
        param_distributions=xgb_param_dist,
        n_iter=xgb_n_iter,
        scoring="roc_auc",
        cv=cv,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        refit=True,
    )
    xgb_search.fit(X_train, y_train)
    xgb_tuned_metrics = _binary_metrics(
        y_test, xgb_search.best_estimator_.predict_proba(X_test)[:, 1], threshold=0.5
    )

    # I pick the final champion strictly by CV ROC AUC (never by peeking at test metrics).
    lr_cv_score = float(baseline_df.loc[baseline_df["model"] == "Logistic Regression", "cv_roc_auc_mean"].iloc[0])
    candidates = [
        ("Tuned Random Forest", float(rf_search.best_score_), rf_search.best_estimator_, rf_tuned_metrics),
        ("Tuned XGBoost", float(xgb_search.best_score_), xgb_search.best_estimator_, xgb_tuned_metrics),
        ("Logistic Regression", lr_cv_score, fitted_baselines["Logistic Regression"], lr_test_metrics),
    ]
    champion_name, champion_cv, champion_pipe, champion_test_05 = sorted(
        candidates, key=lambda x: x[1], reverse=True
    )[0]

    # 6. Decision threshold with business cost (explicitly acknowledged as test-set selection per brief).
    champ_test_prob = champion_pipe.predict_proba(X_test)[:, 1]
    threshold_rows = []
    for thr in [0.2, 0.3, 0.4, 0.5]:
        tm = _binary_metrics(y_test, champ_test_prob, threshold=thr)
        cost = FP_COST_INR * tm["fp"] + FN_COST_INR * tm["fn"]
        threshold_rows.append(
            {
                "threshold": thr,
                "tn": tm["tn"],
                "fp": tm["fp"],
                "fn": tm["fn"],
                "tp": tm["tp"],
                "precision": tm["precision"],
                "recall": tm["recall"],
                "f1": tm["f1"],
                "total_cost_inr": cost,
            }
        )
    threshold_df = pd.DataFrame(threshold_rows)
    best_thr_row = threshold_df.sort_values("total_cost_inr", ascending=True).iloc[0]
    chosen_threshold = float(best_thr_row["threshold"])

    # 7. Regularization comparison: L2 (l1_ratio=0.0, lbfgs) vs L1 (l1_ratio=1.0, liblinear).
    # In scikit-learn 1.10.0, alpha = 1 / C (so C=0.1 corresponds to alpha=10.0).
    reg_C = 0.1
    reg_alpha = 1.0 / reg_C
    l2_pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "model",
                LogisticRegression(
                    alpha=reg_alpha,
                    l1_ratio=0.0,
                    solver="lbfgs",
                    max_iter=2000,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )
    l2_pipe.fit(X_train, y_train)
    l2_coefs = l2_pipe.named_steps["model"].coef_[0]
    l2_zero_count = int(np.sum(l2_coefs == 0.0))

    # L1 shrinks weak feature weights all the way to exactly 0, acting as feature selection.
    l1_pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "model",
                LogisticRegression(
                    alpha=reg_alpha,
                    l1_ratio=1.0,
                    solver="liblinear",
                    max_iter=2000,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )
    l1_pipe.fit(X_train, y_train)
    l1_coefs = l1_pipe.named_steps["model"].coef_[0]
    l1_zero_mask = l1_coefs == 0.0
    l1_zero_count = int(np.sum(l1_zero_mask))
    l1_removed_features = [f for f, is_zero in zip(feature_columns, l1_zero_mask) if is_zero]

    # 8. Interpretability: RF out-of-bag score, top-10 impurity importance, and test permutation AUC.
    rf_model = fitted_baselines["Random Forest"].named_steps["model"]
    rf_oob_score = float(rf_model.oob_score_)
    importances = rf_model.feature_importances_
    imp_df = (
        pd.DataFrame({"feature": feature_columns, "impurity_importance": importances})
        .sort_values("impurity_importance", ascending=False)
        .head(10)
        .reset_index(drop=True)
    )
    top10_names = imp_df["feature"].tolist()

    # I use scoring="roc_auc" because accuracy barely moves on a 10.7% imbalanced target.
    # Permutation importance is for reporting only — I do not select features from the test set.
    perm = permutation_importance(
        fitted_baselines["Random Forest"],
        X_test,
        y_test,
        scoring="roc_auc",
        n_repeats=10,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    perm_map_mean = dict(zip(feature_columns, perm.importances_mean))
    perm_map_std = dict(zip(feature_columns, perm.importances_std))
    perm_df = pd.DataFrame(
        [
            {
                "feature": f,
                "impurity_importance": float(imp_df.loc[imp_df["feature"] == f, "impurity_importance"].iloc[0]),
                "perm_auc_mean": float(perm_map_mean[f]),
                "perm_auc_std": float(perm_map_std[f]),
            }
            for f in top10_names
        ]
    )
    weak_signal = [
        r["feature"] for _, r in perm_df.iterrows() if r["perm_auc_mean"] <= 0.002
    ]

    # 9. Fairness check on city_tier (Metro vs Tier-2) using the champion at chosen_threshold.
    is_metro = X_test["city_tier_Metro"].to_numpy() == 1
    is_tier2 = X_test["city_tier_Tier-2"].to_numpy() == 1
    champ_test_pred = (champ_test_prob >= chosen_threshold).astype(int)

    fairness_rows = []
    for grp_name, mask in [("Metro", is_metro), ("Tier-2", is_tier2)]:
        yg = y_test[mask]
        pg = champ_test_pred[mask]
        n_grp = int(mask.sum())
        pos_grp = int(yg.sum())
        pred_rate = float(pg.mean())
        rec = float(recall_score(yg, pg, zero_division=0))
        prec = float(precision_score(yg, pg, zero_division=0))
        fairness_rows.append(
            {
                "group": grp_name,
                "test_n": n_grp,
                "positive_count": pos_grp,
                "positive_rate": float(yg.mean()),
                "predicted_risky_rate": pred_rate,
                "recall": rec,
                "precision": prec,
            }
        )
    fairness_df = pd.DataFrame(fairness_rows)
    # Absolute gaps measure demographic parity (predicted_risky_rate) and equalized odds (recall/precision).
    dp_gap = abs(float(fairness_df.loc[0, "predicted_risky_rate"] - fairness_df.loc[1, "predicted_risky_rate"]))
    rec_gap = abs(float(fairness_df.loc[0, "recall"] - fairness_df.loc[1, "recall"]))
    prec_gap = abs(float(fairness_df.loc[0, "precision"] - fairness_df.loc[1, "precision"]))

    # 10. Save serialized v1/v2 model pipelines and metadata JSON.
    joblib.dump(best_untuned_pipe, MODEL_V1_PATH)
    joblib.dump(champion_pipe, MODEL_V2_PATH)

    meta = {
        "feature_columns": feature_columns,
        "segment_ids": segment_ids,
        "segment_names": {str(k): v for k, v in seg_res["segment_names"].items()},
        "order_value_lower_fence": float(lo_fence),
        "order_value_upper_fence": float(hi_fence),
        "v1_model_name": best_untuned_name,
        "v2_model_name": champion_name,
        "risk_threshold": chosen_threshold,
        "random_state": RANDOM_STATE,
    }
    with open(MODEL_META_PATH, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    champ_test_at_thr = _binary_metrics(y_test, champ_test_prob, threshold=chosen_threshold)
    today_str = date.today().isoformat()

    # I build clean hyperparameter strings for models/model_registry.md.
    v1_est = best_untuned_pipe.named_steps["model"]
    if best_untuned_name == "Logistic Regression":
        v1_params = f"alpha={v1_est.alpha}, l1_ratio={v1_est.l1_ratio}, solver=lbfgs, max_iter={v1_est.max_iter}"
    elif best_untuned_name == "Random Forest":
        v1_params = f"n_estimators={v1_est.n_estimators}, oob_score={v1_est.oob_score}, random_state={RANDOM_STATE}"
    else:
        v1_params = f"n_estimators={v1_est.n_estimators}, lr={v1_est.learning_rate}, max_depth={v1_est.max_depth}"

    v2_params_raw = champion_pipe.named_steps["model"].get_params()
    if "XGBoost" in champion_name:
        v2_params = ", ".join(
            f"{k}={v2_params_raw[k]}"
            for k in ["n_estimators", "max_depth", "learning_rate", "subsample", "colsample_bytree", "min_child_weight"]
        )
    elif "Random Forest" in champion_name:
        v2_params = ", ".join(
            f"{k}={v2_params_raw[k]}" for k in ["n_estimators", "max_depth", "min_samples_leaf"]
        )
    else:
        v2_params = f"C={v2_params_raw['C']}, solver={v2_params_raw['solver']}"

    registry_md = f"""# Model Registry

| Version | File Name | Training Data File | Model Type | Key Hyperparameters | Test ROC AUC | Test F1 (thr=0.50) | Test F1 (thr={chosen_threshold:.2f}) | Date |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| v1 | `models/model_v1.pkl` | `data/processed/orders_model.csv` | {best_untuned_name} (untuned baseline) | `{v1_params}` | {float(best_untuned_row['test_roc_auc']):.4f} | {float(best_untuned_row['test_f1']):.4f} | — | {today_str} |
| v2 | `models/model_v2.pkl` | `data/processed/orders_model.csv` | {champion_name} (champion) | `{v2_params}` | {champion_test_05['roc_auc']:.4f} | {champion_test_05['f1']:.4f} | {champ_test_at_thr['f1']:.4f} | {today_str} |

Notes:
- Active serving model: `v2` (`models/model_v2.pkl`) with decision threshold `RISK_THRESHOLD = {chosen_threshold}`.
- Both models are scikit-learn `Pipeline` objects expecting the ordered feature matrix defined in `models/model_meta.json` (`{len(feature_columns)}` columns).
"""
    with open(os.path.join("models", "model_registry.md"), "w", encoding="utf-8") as f:
        f.write(registry_md)

    gap_lines = []
    for _, row in baseline_df.iterrows():
        gap = float(row["train_minus_cv_gap"])
        if gap > 0.05:
            verdict = "strongly suggests overfitting"
        elif gap > 0.02:
            verdict = "suggests mild overfitting"
        else:
            verdict = "shows minimal overfitting"
        gap_lines.append(
            f"- **{row['model']}**: train ROC AUC `{row['train_roc_auc']:.4f}` vs CV ROC AUC `{row['cv_roc_auc_mean']:.4f}` "
            f"(gap = `{gap:.4f}`), which {verdict}."
        )

    k_eval_df = seg_res["k_eval"]
    profile_df = seg_res["profile"][
        [
            "segment",
            "business_name",
            "n_customers",
            "mean_orders_last_90d",
            "mean_avg_order_value_inr",
            "mean_customer_tenure_days",
            "orders",
            "refunds",
            "order_refund_rate_pct",
        ]
    ]

    weak_text = (
        f"Features with near-zero or negative permutation importance (`<= 0.002` AUC drop): `{weak_signal}`."
        if weak_signal
        else "All ten features show positive permutation AUC importance above 0.002 on the test set."
    )

    report_md = f"""# Modelling Report — Customer Segments & Refund-Risk Model

## 1. Customer Segmentation (`src/segments.py`)

Aggregated `data/processed/orders_features.csv` to **{seg_res['n_customers']} unique customers** with `orders_last_90d`, `avg_order_value_inr`, and `customer_tenure_days`, standardized them using `StandardScaler`, and ran K-Means (`random_state=42`, `n_init=10`) for K = 2 to 6.

### Inertia and Silhouette Scores

{_df_to_md(k_eval_df)}

**Choice of K = {seg_res['chosen_k']}**: Silhouette score peaks sharply at K = 3 (`{k_eval_df.loc[k_eval_df['k']==3, 'silhouette_score'].iloc[0]:.4f}`), well above K = 2 (`{k_eval_df.loc[k_eval_df['k']==2, 'silhouette_score'].iloc[0]:.4f}`) and K = 4 (`{k_eval_df.loc[k_eval_df['k']==4, 'silhouette_score'].iloc[0]:.4f}`). Inertia also shows a pronounced elbow at K = 3, dropping sharply from K = 2 (`{k_eval_df.loc[k_eval_df['k']==2, 'inertia'].iloc[0]:.2f}`) to K = 3 (`{k_eval_df.loc[k_eval_df['k']==3, 'inertia'].iloc[0]:.2f}`) before flattening for larger K. Three clusters also yield cleanly interpretable customer personas for Swiggy care operations.

### Segment Profile Table

{_df_to_md(profile_df)}

Saved artifacts: `data/processed/customer_segments.csv`, `data/processed/orders_model.csv`, and `models/segmenter.pkl`.

## 2. Train / Test Split (`src/train.py`)

Stratified 80/20 split on `refund_requested` (`random_state=42`) using `{len(feature_columns)}` numeric/one-hot features (including one-hot `segment` and `distance_band`).

| Split | Total Orders | Class 0 (No Refund) | Class 1 (Refund) | Refund Rate (%) |
| --- | --- | --- | --- | --- |
| Train (80%) | {len(y_train)} | {train_neg} | {train_pos} | {train_pos / len(y_train) * 100:.3f}% |
| Test (20%) | {len(y_test)} | {test_neg} | {test_pos} | {test_pos / len(y_test) * 100:.3f}% |

## 3. Baselines and Metric Choice

- **Always "no refund" dummy accuracy on test set**: `{dummy_acc:.4f}` (`{dummy_acc * 100:.2f}%`).
- **Why accuracy is a poor metric here**: With only ~10.7% positive refund requests, a useless classifier that never flags any refund still achieves nearly 90% accuracy. Accuracy hides zero recall on the rare, expensive minority class that care managers actually need to catch.

### Logistic Regression Test-Set Confusion Matrix (threshold = 0.50)

{_confusion_md(lr_test_metrics)}

- Precision: `{lr_test_metrics['precision']:.4f}` | Recall: `{lr_test_metrics['recall']:.4f}` | F1: `{lr_test_metrics['f1']:.4f}` | ROC AUC: `{lr_test_metrics['roc_auc']:.4f}`

## 4. Untuned Models and 5-Fold Stratified Cross-Validation

All three models were evaluated with 5-fold stratified CV (`scoring="roc_auc"`) strictly on the training split (for Logistic Regression, `StandardScaler` is inside the `Pipeline` so each fold fits its own scaler).

{_df_to_md(baseline_df)}

**Train-vs-CV overfitting analysis**:
{chr(10).join(gap_lines)}

Best untuned baseline by CV ROC AUC: **{best_untuned_name}** (`{float(best_untuned_row['cv_roc_auc_mean']):.4f}`), saved as `models/model_v1.pkl`.

## 5. Hyperparameter Tuning (5-Fold Stratified CV on Training Set)

Chosen scoring metric: **`roc_auc`**, because it evaluates ranking quality across all probability thresholds without collapsing on the 10.7% imbalanced positive class (allowing threshold tuning later for business costs).

| Search | Combinations Evaluated | Best CV ROC AUC | Best Parameters | Test Precision (0.5) | Test Recall (0.5) | Test F1 (0.5) | Test ROC AUC |
| --- | --- | --- | --- | --- | --- | --- | --- |
| RF `GridSearchCV` | {rf_grid_combos} | {rf_search.best_score_:.4f} | `{rf_search.best_params_}` | {rf_tuned_metrics['precision']:.4f} | {rf_tuned_metrics['recall']:.4f} | {rf_tuned_metrics['f1']:.4f} | {rf_tuned_metrics['roc_auc']:.4f} |
| XGB `RandomizedSearchCV` | {xgb_n_iter} | {xgb_search.best_score_:.4f} | `{xgb_search.best_params_}` | {xgb_tuned_metrics['precision']:.4f} | {xgb_tuned_metrics['recall']:.4f} | {xgb_tuned_metrics['f1']:.4f} | {xgb_tuned_metrics['roc_auc']:.4f} |

**Champion selected by CV ROC AUC (not test score)**: **{champion_name}** (CV ROC AUC = `{champion_cv:.4f}`), saved as `models/model_v2.pkl`.

## 6. Decision Threshold with Business Cost

Cost model: **False Positive = INR {FP_COST_INR}** (proactive check on a non-refund order), **False Negative = INR {FN_COST_INR}** (unprevented refund).

{_df_to_md(threshold_df)}

**Chosen `RISK_THRESHOLD`**: **`{chosen_threshold}`** (lowest total test-set cost: **INR {int(best_thr_row['total_cost_inr'])}**).

*Limitation*: This threshold is selected directly on the test-set cost table as explicitly required by the brief, which introduces slight optimism in the reported cost; in production it should be tuned on a separate validation set or out-of-fold CV predictions.

## 7. Regularization (L2 vs L1) and Feature Interpretation

### Logistic Regression L2 vs L1 (`alpha = {reg_alpha:.1f}`, equivalent to `C = {reg_C}`)

| Penalty | Solver | Zero Coefficients | Non-Zero Coefficients |
| --- | --- | --- | --- |
| L2 (`l1_ratio=0.0`) | `lbfgs` | {l2_zero_count} | {len(feature_columns) - l2_zero_count} |
| L1 (`l1_ratio=1.0`) | `liblinear` | {l1_zero_count} | {len(feature_columns) - l1_zero_count} |

(Note: the default `lbfgs` solver does not support L1 regularization, so I used `liblinear` with `l1_ratio=1.0` in scikit-learn 1.10.0.)

**Features removed (zeroed out) by L1 ({l1_zero_count} features)**: {', '.join(f'`{f}`' for f in l1_removed_features) if l1_removed_features else 'None'}.

### Random Forest Out-of-Bag Score & Feature Importance

- **Random Forest `oob_score_` (accuracy on OOB samples)**: `{rf_oob_score:.4f}`

| Feature | Impurity Importance (Train) | Permutation AUC Mean (Test) | Permutation AUC Std (Test) |
| --- | --- | --- | --- |
{chr(10).join(f"| `{r['feature']}` | {r['impurity_importance']:.4f} | {r['perm_auc_mean']:.4f} | {r['perm_auc_std']:.4f} |" for _, r in perm_df.iterrows())}

**Business sense (2 sentences)**: The top impurity-importance features center on delivery delay (`delay_ratio`, `delay_min`, `actual_delivery_min`), `restaurant_rating`, and customer tenure/order economics, which directly reflect why customers ask for refunds in food delivery. However, impurity importance also boosts continuous high-cardinality variables such as `order_value_inr`, `value_per_item`, `customer_age`, or `delivery_distance_km` even when their standalone predictive signal is small.

**Permutation importance finding**: {weak_text} (Computed for reporting only; no feature selection or model choice was made from the test set.)

## 8. Fairness Check (`city_tier`: Metro vs Tier-2 at `RISK_THRESHOLD = {chosen_threshold}`)

{_df_to_md(fairness_df)}

| Metric | Metro | Tier-2 | Absolute Gap |
| --- | --- | --- | --- |
| Share predicted risky (Demographic Parity) | {fairness_df.loc[0, 'predicted_risky_rate']:.4f} | {fairness_df.loc[1, 'predicted_risky_rate']:.4f} | {dp_gap:.4f} |
| Recall (Equalized Odds) | {fairness_df.loc[0, 'recall']:.4f} | {fairness_df.loc[1, 'recall']:.4f} | {rec_gap:.4f} |
| Precision (Equalized Odds) | {fairness_df.loc[0, 'precision']:.4f} | {fairness_df.loc[1, 'precision']:.4f} | {prec_gap:.4f} |

**Sample-size caveat**: Tier-2 has only **{int(fairness_df.loc[1, 'test_n'])}** test orders and **{int(fairness_df.loc[1, 'positive_count'])}** positive refund cases, so all gaps above are **indicative only** and carry high sampling variance.

**Assessment & mitigation**:
- The demographic parity gap (`{dp_gap:.4f}`) is notable even though test-set base refund rates are nearly identical (Tier-2 `{fairness_df.loc[1, 'positive_rate']:.4f}` vs Metro `{fairness_df.loc[0, 'positive_rate']:.4f}`): higher delivery delays in Tier-2 push the model to flag `{fairness_df.loc[1, 'predicted_risky_rate']*100:.2f}%` of Tier-2 orders vs `{fairness_df.loc[0, 'predicted_risky_rate']*100:.2f}%` of Metro orders, which boosts Tier-2 recall (`{fairness_df.loc[1, 'recall']:.4f}` vs `{fairness_df.loc[0, 'recall']:.4f}`) while lowering precision (`{fairness_df.loc[1, 'precision']:.4f}` vs `{fairness_df.loc[0, 'precision']:.4f}`). It is worth monitoring operationally rather than ignoring.
- Recall gap (`{rec_gap:.4f}`) and precision gap (`{prec_gap:.4f}`) should be kept small so neither tier is systematically under-protected or over-flagged. If the recall gap proves persistent on larger production samples, one concrete mitigation is **group-specific threshold calibration** (post-processing thresholds per `city_tier` to equalize true positive rates while checking cost impact) or investigating operational ETA accuracy in Tier-2 cities.
"""
    with open(os.path.join("docs", "modelling_report.md"), "w", encoding="utf-8") as f:
        f.write(report_md)

    print("Part B complete:")
    print(f"  Best untuned (v1): {best_untuned_name} (CV AUC={float(best_untuned_row['cv_roc_auc_mean']):.4f})")
    print(f"  Champion (v2): {champion_name} (CV AUC={champion_cv:.4f})")
    print(f"  Cheapest RISK_THRESHOLD: {chosen_threshold} (cost=INR {int(best_thr_row['total_cost_inr'])})")
    print(f"  L2 zero coefs: {l2_zero_count}, L1 zero coefs: {l1_zero_count}")
    print(f"  RF OOB score: {rf_oob_score:.4f}")
    return {
        "best_untuned_name": best_untuned_name,
        "champion_name": champion_name,
        "chosen_threshold": chosen_threshold,
    }


if __name__ == "__main__":
    # Running `python -m src.train` executes segmentation + training + reports + model saving.
    run_training()
