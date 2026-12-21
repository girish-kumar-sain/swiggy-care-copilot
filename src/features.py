"""Part A: Feature engineering for the Swiggy Care Copilot orders table.

How I explain this file:
Here I turn cleaned orders into model-ready features (dates, delivery delays, distance bands,
ordinal membership encoding, and fixed-order one-hot columns). Crucially, I do NOT scale
anything here so that scaling in Part B is fitted only on the training split and never leaks
test data. Using fixed category lists also guarantees that single-row API calls (predict_one)
produce the exact same columns as the 4,000-row batch table (predict_batch).
"""
from __future__ import annotations

import pandas as pd

# I manually chose bin edges that cover the entire delivery_distance_km range (0.4 to 14.0 km).
DISTANCE_BAND_EDGES = [0.0, 2.0, 4.0, 7.0, 15.0]
DISTANCE_BAND_LABELS = ["short", "medium", "long", "very_long"]

# I map membership explicitly so Basic < Silver < Gold (alphabetical order would put Gold below Silver).
MEMBERSHIP_MAP = {"Basic": 0, "Silver": 1, "Gold": 2}

# I lock the nominal category lists here so one-hot encoding always emits the same columns,
# even when build_features runs on a single order dictionary in FastAPI.
NOMINAL_CATEGORIES: dict[str, list[str]] = {
    "city_tier": ["Metro", "Tier-2"],
    "cuisine_category": [
        "Biryani",
        "Chinese",
        "Desserts",
        "Fast Food",
        "North Indian",
        "South Indian",
    ],
    "payment_mode": ["Card", "Cash on Delivery", "UPI", "Wallet"],
    "weather": ["Clear", "Rain"],
}


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build derived, binned, ordinal, and one-hot features from cleaned orders.

    Does NOT scale features so that scaling is fitted exclusively on the training
    split during modelling (Part B). Produces a deterministic column schema for
    both batch tables and single-row API inference.
    """
    # I copy the input DataFrame so callers keep their original data untouched.
    out = df.copy()

    # I parse order_date safely: if it is already datetime64 I reuse it; otherwise I try
    # ISO YYYY-MM-DD first (what orders_clean.csv and /predict-risk send), then DD-MM-YYYY.
    # Checking YYYY-MM-DD first prevents dayfirst=True from swapping month and day when day <= 12.
    if pd.api.types.is_datetime64_any_dtype(out["order_date"]):
        dt = pd.to_datetime(out["order_date"])
    else:
        raw_dates = out["order_date"].astype(str)
        try:
            dt = pd.to_datetime(raw_dates, format="%Y-%m-%d")
        except ValueError:
            try:
                dt = pd.to_datetime(raw_dates, format="%d-%m-%Y")
            except ValueError:
                dt = pd.to_datetime(raw_dates, format="mixed", dayfirst=True)

    # Calendar / time features extracted from order_date.
    out["order_month"] = dt.dt.month.astype(int)
    out["order_dayofweek"] = dt.dt.dayofweek.astype(int)  # Monday=0 .. Sunday=6
    out["is_weekend"] = (out["order_dayofweek"] >= 5).astype(int)

    # Domain-derived features that capture delivery lateness and basket economics.
    out["delay_min"] = out["actual_delivery_min"] - out["promised_eta_min"]
    out["delay_ratio"] = out["delay_min"] / out["promised_eta_min"]
    out["value_per_item"] = out["order_value_inr"] / out["items_count"]

    # I clip distance slightly to [0, 15] so unexpected API distances never produce a NaN band,
    # then bin into short / medium / long / very_long using pd.cut.
    clipped_dist = out["delivery_distance_km"].clip(lower=0.0, upper=15.0)
    out["distance_band"] = pd.cut(
        clipped_dist,
        bins=DISTANCE_BAND_EDGES,
        labels=DISTANCE_BAND_LABELS,
        include_lowest=True,
        right=True,
    ).astype(str)

    # Ordinal encoding of loyalty tier; I raise a clear error if an unseen tier appears.
    out["membership_level_code"] = out["membership_level"].map(MEMBERSHIP_MAP)
    if out["membership_level_code"].isna().any():
        unknown = out.loc[out["membership_level_code"].isna(), "membership_level"].unique().tolist()
        raise ValueError(f"Unknown membership_level value(s): {unknown}")
    out["membership_level_code"] = out["membership_level_code"].astype(int)

    # Fixed-schema one-hot columns (0/1 ints) for all nominal categorical features.
    for col, categories in NOMINAL_CATEGORIES.items():
        for cat in categories:
            out[f"{col}_{cat}"] = (out[col] == cat).astype(int)

    # I keep is_high_value_order strictly boolean when it exists.
    if "is_high_value_order" in out.columns:
        out["is_high_value_order"] = out["is_high_value_order"].astype(bool)

    # I explicitly select and order the output columns so every downstream step sees a fixed schema.
    keep_cols = [
        "order_id",
        "customer_id",
        "order_hour",
        "items_count",
        "order_value_inr",
        "delivery_distance_km",
        "promised_eta_min",
        "actual_delivery_min",
        "restaurant_rating",
        "customer_age",
        "customer_tenure_days",
        "orders_last_90d",
        "avg_order_value_inr",
        "is_high_value_order",
        "order_month",
        "order_dayofweek",
        "is_weekend",
        "delay_min",
        "delay_ratio",
        "value_per_item",
        "distance_band",
        "membership_level_code",
    ]
    for col, categories in NOMINAL_CATEGORIES.items():
        for cat in categories:
            keep_cols.append(f"{col}_{cat}")

    # During training, refund_requested is present and retained as the target;
    # during live inference (/predict-risk), it is absent so I skip it cleanly.
    if "refund_requested" in out.columns:
        keep_cols.append("refund_requested")

    return out[keep_cols].copy()
