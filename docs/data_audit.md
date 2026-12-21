# Data Audit — Swiggy Care Copilot

## Raw Orders Overview

| Metric | Value |
| --- | --- |
| Raw shape (rows, columns) | 4080, 21 |
| Exact duplicate rows | 80 |
| Deduplicated rows | 4000 |
| Distinct customers | 1048 |
| Unique order IDs | 4000 |
| Refund requests (`refund_requested = 1`) | 427 (10.675%) |
| COD orders above 2,000 INR (policy anomaly) | 1 |

## Column Types and Missing Values

| column | dtype | raw_missing | dedup_missing |
| --- | --- | --- | --- |
| order_id | str | 0 | 0 |
| customer_id | str | 0 | 0 |
| order_date | str | 0 | 0 |
| order_hour | int64 | 0 | 0 |
| city | str | 0 | 0 |
| city_tier | str | 0 | 0 |
| cuisine_category | str | 0 | 0 |
| membership_level | str | 0 | 0 |
| payment_mode | str | 0 | 0 |
| weather | str | 0 | 0 |
| items_count | int64 | 0 | 0 |
| order_value_inr | int64 | 0 | 0 |
| delivery_distance_km | float64 | 0 | 0 |
| promised_eta_min | int64 | 0 | 0 |
| actual_delivery_min | int64 | 0 | 0 |
| restaurant_rating | float64 | 169 | 165 |
| customer_age | float64 | 195 | 189 |
| customer_tenure_days | int64 | 0 | 0 |
| orders_last_90d | int64 | 0 | 0 |
| avg_order_value_inr | int64 | 0 | 0 |
| refund_requested | int64 | 0 | 0 |

## Numeric Summary (`df.describe()` on Raw Orders)

| column | count | mean | std | min | 25% | 50% | 75% | max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| order_hour | 4080.0000 | 17.2833 | 3.7804 | 10.0000 | 14.0000 | 18.0000 | 20.0000 | 23.0000 |
| items_count | 4080.0000 | 3.5892 | 1.5836 | 1.0000 | 2.0000 | 3.0000 | 5.0000 | 9.0000 |
| order_value_inr | 4080.0000 | 397.3439 | 370.3997 | 95.0000 | 244.7500 | 312.0000 | 430.0000 | 8874.0000 |
| delivery_distance_km | 4080.0000 | 4.1320 | 2.3687 | 0.4000 | 2.4000 | 3.7000 | 5.4000 | 14.0000 |
| promised_eta_min | 4080.0000 | 36.5123 | 9.9172 | 15.0000 | 29.0000 | 35.0000 | 42.0000 | 80.0000 |
| actual_delivery_min | 4080.0000 | 50.9583 | 18.8397 | 13.0000 | 39.0000 | 49.0000 | 59.0000 | 290.0000 |
| restaurant_rating | 3911.0000 | 4.0840 | 0.4919 | 2.5000 | 3.7000 | 4.1000 | 4.4000 | 5.0000 |
| customer_age | 3885.0000 | 40.7977 | 13.8887 | 18.0000 | 28.0000 | 41.0000 | 53.0000 | 65.0000 |
| customer_tenure_days | 4080.0000 | 557.5735 | 293.4215 | 3.0000 | 417.7500 | 588.0000 | 755.0000 | 1309.0000 |
| orders_last_90d | 4080.0000 | 10.9130 | 5.7751 | 1.0000 | 5.0000 | 13.0000 | 15.0000 | 22.0000 |
| avg_order_value_inr | 4080.0000 | 370.7203 | 184.1743 | 156.0000 | 262.0000 | 298.5000 | 355.0000 | 963.0000 |
| refund_requested | 4080.0000 | 0.1069 | 0.3090 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 |

## Cleaning Choices and Justifications (`src/data.py:clean_orders`)

1. **Duplicate removal**: Exact duplicate rows (80 rows) are dropped keeping the first occurrence (`keep="first"`), leaving exactly 4000 unique orders and zero duplicate `order_id` values.
2. **Date parsing**: `order_date` is stored as text in `DD-MM-YYYY` format and is parsed with explicit `format="%d-%m-%Y"` so day and month are never swapped.
3. **Missing `restaurant_rating` (165 after deduplication, 169 raw)**: Filled with the **median** (`4.1`). The rating scale is bounded between 2.5 and 5.0 and slightly skewed, so the median avoids pulling imputed values toward extreme ratings while staying on a valid observed rating value.
4. **Missing `customer_age` (189 after deduplication, 195 raw)**: Filled with the **median** (`41.0` years). Because ages are discrete integers across 18–65, the median gives a realistic central age unaffected by distribution tails.
5. **High-value order outlier flagging (`is_high_value_order`)**: Using the 1.5 x IQR rule on `order_value_inr` (Q1 = 245.00 INR, Q3 = 429.00 INR, IQR = 184.00 INR, lower fence = -31.00 INR, upper fence = 705.00 INR), **410 orders (10.25%)** are flagged `True` (this includes the 8 injected values between 4,500 and 9,000 INR plus legitimate high-value orders from larger-basket customers). **Why flagging is right instead of deleting**: deleting them would discard legitimate high-spend orders (mostly Silver/Gold group or family orders) and bias the model away from real expensive orders that carry meaningful refund-risk and care cost.

## Clean Output Verification

- Saved to `data/processed/orders_clean.csv`
- Shape: `(4000, 22)`
- Total missing values: `0`
- Unique `order_id`: `4000`

## Feature Engineering Notes (`src/features.py:build_features`)

- Saved to `data/processed/orders_features.csv` with shape `(4000, 37)` and `0` missing values.
- **`distance_band` bin edges and labels**: edges `[0.0, 2.0, 4.0, 7.0, 15.0]` km with `include_lowest=True` and labels `['short', 'medium', 'long', 'very_long']`, covering the full range `0.4` km to `14.0` km with zero missing bands.
- **Why alphabetical integer encoding would be wrong for `membership_level`**: Alphabetical order assigns `Basic=0, Gold=1, Silver=2`, which places Gold below Silver and breaks the real loyalty progression. Using the explicit mapping `{'Basic': 0, 'Silver': 1, 'Gold': 2}` preserves the true domain order `Basic < Silver < Gold`.
- **Why scaling is deferred to modelling (Part B)**: Fitting a scaler inside `build_features` before splitting train and test would leak test-set means and standard deviations into training features and inflate evaluation metrics. Keeping raw unscaled features here ensures the scaler in Part B is fitted strictly on the training split. **Known simplification**: by design, the cleaning imputation medians, IQR outlier fences in Part A, and customer segmentation scaler/K-Means in Part B are computed on all rows before the train/test split; this is acknowledged as a minor simplification rather than a fully nested pipeline.
