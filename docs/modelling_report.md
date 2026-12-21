# Modelling Report — Customer Segments & Refund-Risk Model

## 1. Customer Segmentation (`src/segments.py`)

Aggregated `data/processed/orders_features.csv` to **1048 unique customers** with `orders_last_90d`, `avg_order_value_inr`, and `customer_tenure_days`, standardized them using `StandardScaler`, and ran K-Means (`random_state=42`, `n_init=10`) for K = 2 to 6.

### Inertia and Silhouette Scores

| k | inertia | silhouette_score |
| --- | --- | --- |
| 2.0000 | 1473.6338 | 0.5337 |
| 3.0000 | 465.9061 | 0.7000 |
| 4.0000 | 362.4480 | 0.5825 |
| 5.0000 | 305.2331 | 0.5777 |
| 6.0000 | 260.3505 | 0.4919 |

**Choice of K = 3**: Silhouette score peaks sharply at K = 3 (`0.7000`), well above K = 2 (`0.5337`) and K = 4 (`0.5825`). Inertia also shows a pronounced elbow at K = 3, dropping sharply from K = 2 (`1473.63`) to K = 3 (`465.91`) before flattening for larger K. Three clusters also yield cleanly interpretable customer personas for Swiggy care operations.

### Segment Profile Table

| segment | business_name | n_customers | mean_orders_last_90d | mean_avg_order_value_inr | mean_customer_tenure_days | orders | refunds | order_refund_rate_pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | New / Occasional | 366 | 2.2213 | 325.9481 | 60.9863 | 675 | 77 | 11.4074 |
| 1 | Frequent Loyalists | 412 | 14.0049 | 278.5850 | 704.5728 | 2605 | 258 | 9.9040 |
| 2 | High-Value Regulars | 270 | 5.1222 | 740.0037 | 510.9926 | 720 | 92 | 12.7778 |

Saved artifacts: `data/processed/customer_segments.csv`, `data/processed/orders_model.csv`, and `models/segmenter.pkl`.

## 2. Train / Test Split (`src/train.py`)

Stratified 80/20 split on `refund_requested` (`random_state=42`) using `40` numeric/one-hot features (including one-hot `segment` and `distance_band`).

| Split | Total Orders | Class 0 (No Refund) | Class 1 (Refund) | Refund Rate (%) |
| --- | --- | --- | --- | --- |
| Train (80%) | 3200 | 2858 | 342 | 10.688% |
| Test (20%) | 800 | 715 | 85 | 10.625% |

## 3. Baselines and Metric Choice

- **Always "no refund" dummy accuracy on test set**: `0.8938` (`89.38%`).
- **Why accuracy is a poor metric here**: With only ~10.7% positive refund requests, a useless classifier that never flags any refund still achieves nearly 90% accuracy. Accuracy hides zero recall on the rare, expensive minority class that care managers actually need to catch.

### Logistic Regression Test-Set Confusion Matrix (threshold = 0.50)

| Actual \ Predicted | Predicted 0 (No Refund) | Predicted 1 (Refund) |
| --- | --- | --- |
| **Actual 0 (No Refund)** | 713 (TN) | 2 (FP) |
| **Actual 1 (Refund)** | 67 (FN) | 18 (TP) |

- Precision: `0.9000` | Recall: `0.2118` | F1: `0.3429` | ROC AUC: `0.7909`

## 4. Untuned Models and 5-Fold Stratified Cross-Validation

All three models were evaluated with 5-fold stratified CV (`scoring="roc_auc"`) strictly on the training split (for Logistic Regression, `StandardScaler` is inside the `Pipeline` so each fold fits its own scaler).

| model | train_roc_auc | cv_roc_auc_mean | cv_roc_auc_std | train_minus_cv_gap | test_precision | test_recall | test_f1 | test_roc_auc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Logistic Regression | 0.7896 | 0.7647 | 0.0301 | 0.0249 | 0.9000 | 0.2118 | 0.3429 | 0.7909 |
| Random Forest | 1.0000 | 0.7414 | 0.0196 | 0.2586 | 0.9444 | 0.2000 | 0.3301 | 0.7393 |
| XGBoost | 0.9525 | 0.7464 | 0.0265 | 0.2061 | 0.8000 | 0.2353 | 0.3636 | 0.7447 |

**Train-vs-CV overfitting analysis**:
- **Logistic Regression**: train ROC AUC `0.7896` vs CV ROC AUC `0.7647` (gap = `0.0249`), which suggests mild overfitting.
- **Random Forest**: train ROC AUC `1.0000` vs CV ROC AUC `0.7414` (gap = `0.2586`), which strongly suggests overfitting.
- **XGBoost**: train ROC AUC `0.9525` vs CV ROC AUC `0.7464` (gap = `0.2061`), which strongly suggests overfitting.

Best untuned baseline by CV ROC AUC: **Logistic Regression** (`0.7647`), saved as `models/model_v1.pkl`.

## 5. Hyperparameter Tuning (5-Fold Stratified CV on Training Set)

Chosen scoring metric: **`roc_auc`**, because it evaluates ranking quality across all probability thresholds without collapsing on the 10.7% imbalanced positive class (allowing threshold tuning later for business costs).

| Search | Combinations Evaluated | Best CV ROC AUC | Best Parameters | Test Precision (0.5) | Test Recall (0.5) | Test F1 (0.5) | Test ROC AUC |
| --- | --- | --- | --- | --- | --- | --- | --- |
| RF `GridSearchCV` | 27 | 0.7641 | `{'model__max_depth': 4, 'model__min_samples_leaf': 10, 'model__n_estimators': 300}` | 1.0000 | 0.1765 | 0.3000 | 0.7818 |
| XGB `RandomizedSearchCV` | 20 | 0.7679 | `{'model__subsample': 0.8, 'model__n_estimators': 200, 'model__min_child_weight': 7, 'model__max_depth': 4, 'model__learning_rate': 0.01, 'model__colsample_bytree': 1.0}` | 1.0000 | 0.1882 | 0.3168 | 0.7844 |

**Champion selected by CV ROC AUC (not test score)**: **Tuned XGBoost** (CV ROC AUC = `0.7679`), saved as `models/model_v2.pkl`.

## 6. Decision Threshold with Business Cost

Cost model: **False Positive = INR 15** (proactive check on a non-refund order), **False Negative = INR 120** (unprevented refund).

| threshold | tn | fp | fn | tp | precision | recall | f1 | total_cost_inr |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.2000 | 656.0000 | 59.0000 | 47.0000 | 38.0000 | 0.3918 | 0.4471 | 0.4176 | 6525.0000 |
| 0.3000 | 698.0000 | 17.0000 | 59.0000 | 26.0000 | 0.6047 | 0.3059 | 0.4062 | 7335.0000 |
| 0.4000 | 712.0000 | 3.0000 | 66.0000 | 19.0000 | 0.8636 | 0.2235 | 0.3551 | 7965.0000 |
| 0.5000 | 715.0000 | 0.0000 | 69.0000 | 16.0000 | 1.0000 | 0.1882 | 0.3168 | 8280.0000 |

**Chosen `RISK_THRESHOLD`**: **`0.2`** (lowest total test-set cost: **INR 6525**).

*Limitation*: This threshold is selected directly on the test-set cost table as explicitly required by the brief, which introduces slight optimism in the reported cost; in production it should be tuned on a separate validation set or out-of-fold CV predictions.

## 7. Regularization (L2 vs L1) and Feature Interpretation

### Logistic Regression L2 vs L1 (`alpha = 10.0`, equivalent to `C = 0.1`)

| Penalty | Solver | Zero Coefficients | Non-Zero Coefficients |
| --- | --- | --- | --- |
| L2 (`l1_ratio=0.0`) | `lbfgs` | 0 | 40 |
| L1 (`l1_ratio=1.0`) | `liblinear` | 25 | 15 |

(Note: the default `lbfgs` solver does not support L1 regularization, so I used `liblinear` with `l1_ratio=1.0` in scikit-learn 1.10.0.)

**Features removed (zeroed out) by L1 (25 features)**: `order_value_inr`, `delivery_distance_km`, `promised_eta_min`, `customer_age`, `customer_tenure_days`, `is_high_value_order`, `order_month`, `order_dayofweek`, `is_weekend`, `delay_ratio`, `value_per_item`, `membership_level_code`, `city_tier_Metro`, `city_tier_Tier-2`, `cuisine_category_North Indian`, `cuisine_category_South Indian`, `payment_mode_Card`, `payment_mode_Cash on Delivery`, `payment_mode_Wallet`, `weather_Clear`, `weather_Rain`, `distance_band_medium`, `segment_0`, `segment_1`, `segment_2`.

### Random Forest Out-of-Bag Score & Feature Importance

- **Random Forest `oob_score_` (accuracy on OOB samples)**: `0.9044`

| Feature | Impurity Importance (Train) | Permutation AUC Mean (Test) | Permutation AUC Std (Test) |
| --- | --- | --- | --- |
| `delay_ratio` | 0.1107 | 0.0323 | 0.0177 |
| `delay_min` | 0.0971 | 0.0233 | 0.0157 |
| `actual_delivery_min` | 0.0900 | 0.0119 | 0.0086 |
| `value_per_item` | 0.0563 | -0.0026 | 0.0086 |
| `order_value_inr` | 0.0544 | -0.0062 | 0.0076 |
| `avg_order_value_inr` | 0.0519 | -0.0019 | 0.0084 |
| `restaurant_rating` | 0.0504 | 0.0196 | 0.0103 |
| `delivery_distance_km` | 0.0502 | -0.0052 | 0.0077 |
| `customer_tenure_days` | 0.0502 | -0.0081 | 0.0050 |
| `promised_eta_min` | 0.0448 | -0.0041 | 0.0083 |

**Business sense (2 sentences)**: The top impurity-importance features center on delivery delay (`delay_ratio`, `delay_min`, `actual_delivery_min`), `restaurant_rating`, and customer tenure/order economics, which directly reflect why customers ask for refunds in food delivery. However, impurity importance also boosts continuous high-cardinality variables such as `order_value_inr`, `value_per_item`, `customer_age`, or `delivery_distance_km` even when their standalone predictive signal is small.

**Permutation importance finding**: Features with near-zero or negative permutation importance (`<= 0.002` AUC drop): `['value_per_item', 'order_value_inr', 'avg_order_value_inr', 'delivery_distance_km', 'customer_tenure_days', 'promised_eta_min']`. (Computed for reporting only; no feature selection or model choice was made from the test set.)

## 8. Fairness Check (`city_tier`: Metro vs Tier-2 at `RISK_THRESHOLD = 0.2`)

| group | test_n | positive_count | positive_rate | predicted_risky_rate | recall | precision |
| --- | --- | --- | --- | --- | --- | --- |
| Metro | 634 | 67 | 0.1057 | 0.1088 | 0.4328 | 0.4203 |
| Tier-2 | 166 | 18 | 0.1084 | 0.1687 | 0.5000 | 0.3214 |

| Metric | Metro | Tier-2 | Absolute Gap |
| --- | --- | --- | --- |
| Share predicted risky (Demographic Parity) | 0.1088 | 0.1687 | 0.0598 |
| Recall (Equalized Odds) | 0.4328 | 0.5000 | 0.0672 |
| Precision (Equalized Odds) | 0.4203 | 0.3214 | 0.0989 |

**Sample-size caveat**: Tier-2 has only **166** test orders and **18** positive refund cases, so all gaps above are **indicative only** and carry high sampling variance.

**Assessment & mitigation**:
- The demographic parity gap (`0.0598`) is notable even though test-set base refund rates are nearly identical (Tier-2 `0.1084` vs Metro `0.1057`): higher delivery delays in Tier-2 push the model to flag `16.87%` of Tier-2 orders vs `10.88%` of Metro orders, which boosts Tier-2 recall (`0.5000` vs `0.4328`) while lowering precision (`0.3214` vs `0.4203`). It is worth monitoring operationally rather than ignoring.
- Recall gap (`0.0672`) and precision gap (`0.0989`) should be kept small so neither tier is systematically under-protected or over-flagged. If the recall gap proves persistent on larger production samples, one concrete mitigation is **group-specific threshold calibration** (post-processing thresholds per `city_tier` to equalize true positive rates while checking cost impact) or investigating operational ETA accuracy in Tier-2 cities.
