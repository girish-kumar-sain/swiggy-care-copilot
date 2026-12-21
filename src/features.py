"""Part A: Feature engineering for the Swiggy Care Copilot orders table."""
from __future__ import annotations

import pandas as pd

DISTANCE_BAND_EDGES = [0.0, 2.0, 4.0, 7.0, 15.0]
DISTANCE_BAND_LABELS = ["short", "medium", "long", "very_long"]

MEMBERSHIP_MAP = {"Basic": 0, "Silver": 1, "Gold": 2}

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
    out = df.copy()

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

    # Date-time features
    out["order_month"] = dt.dt.month.astype(int)
    out["order_dayofweek"] = dt.dt.dayofweek.astype(int)
    out["is_weekend"] = (out["order_dayofweek"] >= 5).astype(int)

    # Derived features
    out["delay_min"] = out["actual_delivery_min"] - out["promised_eta_min"]
    out["delay_ratio"] = out["delay_min"] / out["promised_eta_min"]
    out["value_per_item"] = out["order_value_inr"] / out["items_count"]

    # Binned distance feature covering the full observed range (0.4 to 14.0 km)
    clipped_dist = out["delivery_distance_km"].clip(lower=0.0, upper=15.0)
    out["distance_band"] = pd.cut(
        clipped_dist,
        bins=DISTANCE_BAND_EDGES,
        labels=DISTANCE_BAND_LABELS,
        include_lowest=True,
        right=True,
    ).astype(str)

    # Ordinal encoding preserving Basic < Silver < Gold
    out["membership_level_code"] = out["membership_level"].map(MEMBERSHIP_MAP)
    if out["membership_level_code"].isna().any():
        unknown = out.loc[out["membership_level_code"].isna(), "membership_level"].unique().tolist()
        raise ValueError(f"Unknown membership_level value(s): {unknown}")
    out["membership_level_code"] = out["membership_level_code"].astype(int)

    # One-hot encoding with fixed category lists for deterministic single-row inference
    for col, categories in NOMINAL_CATEGORIES.items():
        for cat in categories:
            out[f"{col}_{cat}"] = (out[col] == cat).astype(int)

    # Ensure boolean flag is stored consistently if present
    if "is_high_value_order" in out.columns:
        out["is_high_value_order"] = out["is_high_value_order"].astype(bool)

    # Retain required identifier and target columns plus engineered/numeric columns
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

    if "refund_requested" in out.columns:
        keep_cols.append("refund_requested")

    return out[keep_cols].copy()
