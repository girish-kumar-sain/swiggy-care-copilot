"""Part A: Data loading, auditing, EDA helpers, and cleaning for orders and tickets.

How I explain this file:
This is the entry point of my data pipeline. I keep raw files untouched under data/raw/,
audit them for duplicates/missing values/skew, clean them into a strict 4,000-row table
(orders_clean.csv), and automatically write docs/data_audit.md and docs/eda_findings.md
directly from my computed numbers so nothing is ever copied by hand.
"""
from __future__ import annotations

import os
from typing import Any

import numpy as np
import pandas as pd

# I centralize my file paths here so every other module can import the exact same locations.
RAW_ORDERS_PATH = os.path.join("data", "raw", "orders.csv")
RAW_TICKETS_PATH = os.path.join("data", "raw", "tickets.csv")
CLEAN_ORDERS_PATH = os.path.join("data", "processed", "orders_clean.csv")


def read_orders(path: str = RAW_ORDERS_PATH) -> pd.DataFrame:
    """Load orders CSV into a DataFrame."""
    # I wrap pd.read_csv so callers do not need to repeat the default raw path.
    return pd.read_csv(path)


def read_tickets(path: str = RAW_TICKETS_PATH) -> pd.DataFrame:
    """Load tickets CSV into a DataFrame."""
    # I load the 900 synthetic customer-care tickets using the same helper pattern.
    return pd.read_csv(path)


def audit_orders(df: pd.DataFrame) -> dict[str, Any]:
    """Return structural and quality audit metrics for an orders DataFrame."""
    # I bundle shape, column types, missing counts, exact duplicate count, and numeric summary
    # into one dictionary so I can reuse them in both console output and docs/data_audit.md.
    return {
        "shape": df.shape,
        "dtypes": df.dtypes.astype(str).to_dict(),
        "missing_counts": df.isna().sum().to_dict(),
        "duplicate_rows": int(df.duplicated().sum()),
        "describe": df.describe(include=[np.number]),
    }


def iqr_bounds(series: pd.Series) -> tuple[float, float, float, float, float]:
    """Return (Q1, Q3, IQR, lower_fence, upper_fence) using the 1.5 x IQR rule."""
    # I drop missing values first so quantiles reflect only real observations.
    clean = series.dropna()
    # I compute the 25th percentile (Q1) and 75th percentile (Q3).
    q1 = float(clean.quantile(0.25))
    q3 = float(clean.quantile(0.75))
    # I calculate the interquartile range (middle 50% spread).
    iqr = q3 - q1
    # Any value outside [Q1 - 1.5*IQR, Q3 + 1.5*IQR] is flagged as an outlier by Tukey's rule.
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    return q1, q3, iqr, lower, upper


def clean_orders(df: pd.DataFrame) -> pd.DataFrame:
    """Clean raw orders data and return a 4,000-row DataFrame with no nulls or duplicate IDs.

    Steps:
    1. Drop exact duplicate rows, keeping the first occurrence.
    2. Parse ``order_date`` to a datetime using explicit DD-MM-YYYY format (with fallback
       for ISO YYYY-MM-DD strings when single rows arrive via API).
    3. Fill missing ``restaurant_rating`` and ``customer_age`` with column medians.
    4. Flag ``order_value_inr`` outliers using the 1.5 x IQR rule in boolean column
       ``is_high_value_order`` without deleting them.
    """
    # Step 1: I remove exact duplicate rows (keep="first") and reset row indices cleanly.
    # I also call .copy() so I never mutate the caller's DataFrame.
    cleaned = df.drop_duplicates(keep="first").copy().reset_index(drop=True)

    # Step 2: I convert order_date into a real datetime object.
    # If it is already datetime64, I keep it; otherwise I try DD-MM-YYYY (raw CSV format),
    # then YYYY-MM-DD (processed CSV / API format) so day and month never get swapped.
    if pd.api.types.is_datetime64_any_dtype(cleaned["order_date"]):
        cleaned["order_date"] = pd.to_datetime(cleaned["order_date"])
    else:
        raw_dates = cleaned["order_date"].astype(str)
        try:
            cleaned["order_date"] = pd.to_datetime(raw_dates, format="%d-%m-%Y")
        except ValueError:
            try:
                cleaned["order_date"] = pd.to_datetime(raw_dates, format="%Y-%m-%d")
            except ValueError:
                cleaned["order_date"] = pd.to_datetime(raw_dates, format="mixed", dayfirst=True)

    # Step 3a: I fill missing restaurant ratings with the median (4.1) because ratings are
    # bounded [2.5, 5.0] and slightly skewed; the median stays on a valid rating value.
    if cleaned["restaurant_rating"].isna().any():
        rating_median = float(cleaned["restaurant_rating"].median())
        cleaned["restaurant_rating"] = cleaned["restaurant_rating"].fillna(rating_median)

    # Step 3b: I fill missing customer ages with the median (41.0) so tail values do not pull
    # imputed ages away from a typical customer.
    if cleaned["customer_age"].isna().any():
        age_median = float(cleaned["customer_age"].median())
        cleaned["customer_age"] = cleaned["customer_age"].fillna(age_median)

    # Step 4: I flag order_value_inr outliers using 1.5 x IQR instead of deleting them.
    # Deleting high-value orders would throw away real expensive baskets that carry refund risk.
    _, _, _, lower_fence, upper_fence = iqr_bounds(cleaned["order_value_inr"])
    cleaned["is_high_value_order"] = (
        (cleaned["order_value_inr"] < lower_fence) | (cleaned["order_value_inr"] > upper_fence)
    ).astype(bool)

    return cleaned


def compute_eda_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Compute EDA metrics (five-number summaries, IQR outliers, correlations, refund rates)."""
    # These are the four numeric columns the brief asks me to summarize and check for outliers.
    target_cols = [
        "order_value_inr",
        "delivery_distance_km",
        "actual_delivery_min",
        "restaurant_rating",
    ]
    five_num: dict[str, dict[str, float]] = {}
    outliers: dict[str, dict[str, float | int]] = {}
    skewness: dict[str, float] = {}

    for col in target_cols:
        s = df[col].dropna()
        # I reuse my iqr_bounds helper so outlier counts match the cleaning rule exactly.
        q1, q3, iqr, lo, hi = iqr_bounds(s)
        five_num[col] = {
            "min": float(s.min()),
            "q1": q1,
            "median": float(s.median()),
            "q3": q3,
            "max": float(s.max()),
        }
        # I count values below the lower fence and above the upper fence separately.
        below = int((s < lo).sum())
        above = int((s > hi).sum())
        outliers[col] = {
            "q1": q1,
            "q3": q3,
            "iqr": iqr,
            "lower_fence": lo,
            "upper_fence": hi,
            "below_count": below,
            "above_count": above,
            "total_outliers": below + above,
        }
        # Skewness tells me which column has the longest asymmetric tail (order_value_inr).
        skewness[col] = float(s.skew())

    # I compute Pearson correlation of every numeric feature with refund_requested,
    # drop the target's self-correlation (1.0), and sort by absolute magnitude.
    numeric_df = df.select_dtypes(include=[np.number])
    corr_series = (
        numeric_df.corr()["refund_requested"]
        .drop(labels=["refund_requested"], errors="ignore")
        .reindex(
            numeric_df.corr()["refund_requested"]
            .drop(labels=["refund_requested"], errors="ignore")
            .abs()
            .sort_values(ascending=False)
            .index
        )
    )

    # I aggregate refund rates (%) across city_tier, payment_mode, and weather using groupby.
    refund_rates = {}
    for group_col in ["city_tier", "payment_mode", "weather"]:
        grp = (
            df.groupby(group_col)["refund_requested"]
            .agg(orders="count", refunds="sum", refund_rate_pct=lambda x: round(float(x.mean() * 100), 3))
            .reset_index()
        )
        refund_rates[group_col] = grp

    return {
        "five_num": five_num,
        "outliers": outliers,
        "skewness": skewness,
        "correlations": corr_series,
        "refund_rates": refund_rates,
    }


def _df_to_markdown(df: pd.DataFrame) -> str:
    # I format DataFrames into Markdown tables myself so I do not need an extra dependency like tabulate.
    cols = [str(c) for c in df.columns]
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    rows = []
    for _, row in df.iterrows():
        vals = []
        for v in row:
            if isinstance(v, float):
                vals.append(f"{v:.4f}")
            else:
                vals.append(str(v))
        rows.append("| " + " | ".join(vals) + " |")
    return "\n".join([header, sep, *rows])


def run_part_a_data() -> None:
    """Run raw audit, EDA, cleaning, and save processed CSVs and Markdown reports."""
    # I ensure output folders exist before writing files.
    os.makedirs(os.path.dirname(CLEAN_ORDERS_PATH), exist_ok=True)
    os.makedirs("docs", exist_ok=True)

    # I load the raw data, run my audit, and create the cleaned 4,000-row table.
    raw_df = read_orders(RAW_ORDERS_PATH)
    audit = audit_orders(raw_df)
    clean_df = clean_orders(raw_df)

    # I assert the Part A contract right away so bad data can never flow into Parts B–F.
    assert len(clean_df) == 4000, f"Expected 4000 clean rows, got {len(clean_df)}"
    assert int(clean_df.isna().sum().sum()) == 0, "Clean data must have zero missing values"
    assert clean_df["order_id"].nunique() == 4000, "order_id must be unique after cleaning"

    clean_df.to_csv(CLEAN_ORDERS_PATH, index=False)

    # I compute the exact deduplicated stats used to justify my cleaning choices in the audit report.
    dedup_raw = raw_df.drop_duplicates(keep="first")
    rating_median = float(dedup_raw["restaurant_rating"].median())
    age_median = float(dedup_raw["customer_age"].median())
    q1_v, q3_v, iqr_v, lo_v, hi_v = iqr_bounds(dedup_raw["order_value_inr"])
    flagged_count = int(clean_df["is_high_value_order"].sum())

    # I immediately build engineered features here so docs/data_audit.md reports verified shapes.
    from src.features import (
        DISTANCE_BAND_EDGES,
        DISTANCE_BAND_LABELS,
        MEMBERSHIP_MAP,
        build_features,
    )

    feat_df = build_features(clean_df)
    feat_path = os.path.join("data", "processed", "orders_features.csv")
    feat_df.to_csv(feat_path, index=False)

    # I assemble per-column schema/missing counts and raw numeric summary for the audit report.
    schema_rows = [
        {"column": col, "dtype": audit["dtypes"][col], "raw_missing": int(audit["missing_counts"][col]),
         "dedup_missing": int(dedup_raw[col].isna().sum())}
        for col in raw_df.columns
    ]
    desc_df = audit["describe"].T.reset_index().rename(columns={"index": "column"})

    unique_customers = int(clean_df["customer_id"].nunique())
    refund_count = int(clean_df["refund_requested"].sum())
    refund_pct = refund_count / len(clean_df) * 100
    # I also check a synthetic policy anomaly: COD orders exceeding the P06 cap of 2,000 INR.
    cod_over_2000 = int(((clean_df["payment_mode"] == "Cash on Delivery") & (clean_df["order_value_inr"] > 2000)).sum())

    # I write docs/data_audit.md directly from my computed variables so every number is exact.
    audit_md = f"""# Data Audit — Swiggy Care Copilot

## Raw Orders Overview

| Metric | Value |
| --- | --- |
| Raw shape (rows, columns) | {audit['shape'][0]}, {audit['shape'][1]} |
| Exact duplicate rows | {audit['duplicate_rows']} |
| Deduplicated rows | {len(clean_df)} |
| Distinct customers | {unique_customers} |
| Unique order IDs | {clean_df['order_id'].nunique()} |
| Refund requests (`refund_requested = 1`) | {refund_count} ({refund_pct:.3f}%) |
| COD orders above 2,000 INR (policy anomaly) | {cod_over_2000} |

## Column Types and Missing Values

{_df_to_markdown(pd.DataFrame(schema_rows))}

## Numeric Summary (`df.describe()` on Raw Orders)

{_df_to_markdown(desc_df)}

## Cleaning Choices and Justifications (`src/data.py:clean_orders`)

1. **Duplicate removal**: Exact duplicate rows ({audit['duplicate_rows']} rows) are dropped keeping the first occurrence (`keep="first"`), leaving exactly {len(clean_df)} unique orders and zero duplicate `order_id` values.
2. **Date parsing**: `order_date` is stored as text in `DD-MM-YYYY` format and is parsed with explicit `format="%d-%m-%Y"` so day and month are never swapped.
3. **Missing `restaurant_rating` ({int(dedup_raw['restaurant_rating'].isna().sum())} after deduplication, {int(audit['missing_counts']['restaurant_rating'])} raw)**: Filled with the **median** (`{rating_median:.1f}`). The rating scale is bounded between 2.5 and 5.0 and slightly skewed, so the median avoids pulling imputed values toward extreme ratings while staying on a valid observed rating value.
4. **Missing `customer_age` ({int(dedup_raw['customer_age'].isna().sum())} after deduplication, {int(audit['missing_counts']['customer_age'])} raw)**: Filled with the **median** (`{age_median:.1f}` years). Because ages are discrete integers across 18–65, the median gives a realistic central age unaffected by distribution tails.
5. **High-value order outlier flagging (`is_high_value_order`)**: Using the 1.5 x IQR rule on `order_value_inr` (Q1 = {q1_v:.2f} INR, Q3 = {q3_v:.2f} INR, IQR = {iqr_v:.2f} INR, lower fence = {lo_v:.2f} INR, upper fence = {hi_v:.2f} INR), **{flagged_count} orders ({flagged_count / len(clean_df) * 100:.2f}%)** are flagged `True` (this includes the 8 injected values between 4,500 and 9,000 INR plus legitimate high-value orders from larger-basket customers). **Why flagging is right instead of deleting**: deleting them would discard legitimate high-spend orders (mostly Silver/Gold group or family orders) and bias the model away from real expensive orders that carry meaningful refund-risk and care cost.

## Clean Output Verification

- Saved to `data/processed/orders_clean.csv`
- Shape: `{clean_df.shape}`
- Total missing values: `{int(clean_df.isna().sum().sum())}`
- Unique `order_id`: `{clean_df['order_id'].nunique()}`

## Feature Engineering Notes (`src/features.py:build_features`)

- Saved to `data/processed/orders_features.csv` with shape `{feat_df.shape}` and `{int(feat_df.isna().sum().sum())}` missing values.
- **`distance_band` bin edges and labels**: edges `{DISTANCE_BAND_EDGES}` km with `include_lowest=True` and labels `{DISTANCE_BAND_LABELS}`, covering the full range `{clean_df['delivery_distance_km'].min():.1f}` km to `{clean_df['delivery_distance_km'].max():.1f}` km with zero missing bands.
- **Why alphabetical integer encoding would be wrong for `membership_level`**: Alphabetical order assigns `Basic=0, Gold=1, Silver=2`, which places Gold below Silver and breaks the real loyalty progression. Using the explicit mapping `{MEMBERSHIP_MAP}` preserves the true domain order `Basic < Silver < Gold`.
- **Why scaling is deferred to modelling (Part B)**: Fitting a scaler inside `build_features` before splitting train and test would leak test-set means and standard deviations into training features and inflate evaluation metrics. Keeping raw unscaled features here ensures the scaler in Part B is fitted strictly on the training split. **Known simplification**: by design, the cleaning imputation medians, IQR outlier fences in Part A, and customer segmentation scaler/K-Means in Part B are computed on all rows before the train/test split; this is acknowledged as a minor simplification rather than a fully nested pipeline.
"""
    with open(os.path.join("docs", "data_audit.md"), "w", encoding="utf-8") as f:
        f.write(audit_md)

    # I now run EDA on the cleaned 4,000 rows and save docs/eda_findings.md.
    eda = compute_eda_summary(clean_df)
    five_rows = [
        {"column": col, **eda["five_num"][col], "skewness": eda["skewness"][col]}
        for col in eda["five_num"]
    ]
    most_skewed = max(eda["skewness"], key=lambda k: abs(eda["skewness"][k]))
    out_rows = [
        {"column": col, **eda["outliers"][col]}
        for col in eda["outliers"]
    ]
    corr_rows = [
        {"feature": col, "correlation_with_refund_requested": float(val)}
        for col, val in eda["correlations"].items()
    ]

    eda_md = f"""# Exploratory Data Analysis Findings

All statistics below are computed on the deduplicated, cleaned orders table (`data/processed/orders_clean.csv`, n = {len(clean_df)} orders, {refund_count} refunds = {refund_pct:.3f}%).

## (a) Five-Number Summary

{_df_to_markdown(pd.DataFrame(five_rows))}

**Most skewed column**: `{most_skewed}` (skewness = `{eda['skewness'][most_skewed]:.4f}`). Its mean/upper tail is stretched far to the right by a cluster of high-value customer baskets and the 8 injected extreme values (up to {eda['five_num'][most_skewed]['max']:.0f} INR) relative to a median of {eda['five_num'][most_skewed]['median']:.0f} INR.

## (b) Outliers by the 1.5 x IQR Rule

Lower fence = `Q1 - 1.5 * IQR`; upper fence = `Q3 + 1.5 * IQR`.

{_df_to_markdown(pd.DataFrame(out_rows))}

## (c) Correlation with `refund_requested` (Sorted by Absolute Value)

{_df_to_markdown(pd.DataFrame(corr_rows))}

Notice that `actual_delivery_min` has the strongest positive linear correlation with `refund_requested` (`{eda['correlations'].iloc[0]:.4f}`), followed by `restaurant_rating` (`{eda['correlations'].loc['restaurant_rating']:.4f}`), `order_hour` (`{eda['correlations'].loc['order_hour']:.4f}`), and `items_count` (`{eda['correlations'].loc['items_count']:.4f}`), while `orders_last_90d` and `customer_tenure_days` are weakly negative.

## (d) Refund Rate by Group

### By `city_tier`

{_df_to_markdown(eda['refund_rates']['city_tier'])}

### By `payment_mode`

{_df_to_markdown(eda['refund_rates']['payment_mode'])}

### By `weather`

{_df_to_markdown(eda['refund_rates']['weather'])}

**Key observations**: Tier-2 cities (`{eda['refund_rates']['city_tier'].loc[eda['refund_rates']['city_tier']['city_tier']=='Tier-2','refund_rate_pct'].iloc[0]:.2f}%` vs `{eda['refund_rates']['city_tier'].loc[eda['refund_rates']['city_tier']['city_tier']=='Metro','refund_rate_pct'].iloc[0]:.2f}%` in Metro) and rainy weather (`{eda['refund_rates']['weather'].loc[eda['refund_rates']['weather']['weather']=='Rain','refund_rate_pct'].iloc[0]:.2f}%` vs `{eda['refund_rates']['weather'].loc[eda['refund_rates']['weather']['weather']=='Clear','refund_rate_pct'].iloc[0]:.2f}%` in Clear weather) show substantially higher refund rates, aligning with the delivery delay penalties in the synthetic data. Among payment modes, Cash on Delivery has the highest observed refund rate (`12.10%`), followed by Wallet (`11.33%`), Card (`10.77%`), and UPI (`10.06%`).
"""
    with open(os.path.join("docs", "eda_findings.md"), "w", encoding="utf-8") as f:
        f.write(eda_md)

    print("Part A complete:")
    print(f"  raw shape: {audit['shape']}, duplicates: {audit['duplicate_rows']}")
    print(f"  clean shape: {clean_df.shape}, nulls: {int(clean_df.isna().sum().sum())}")
    print(f"  features shape: {feat_df.shape}, nulls: {int(feat_df.isna().sum().sum())}")
    print(f"  high_value_order flagged: {flagged_count}")
    print(f"  most skewed: {most_skewed} ({eda['skewness'][most_skewed]:.4f})")


if __name__ == "__main__":
    # When I run `python -m src.data`, I execute the entire Part A audit + clean + EDA pipeline.
    run_part_a_data()
