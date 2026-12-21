"""Part B: Customer segmentation using standardized K-Means clustering."""
from __future__ import annotations

import os
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

FEATURES_PATH = os.path.join("data", "processed", "orders_features.csv")
CUSTOMER_SEGMENTS_PATH = os.path.join("data", "processed", "customer_segments.csv")
ORDERS_MODEL_PATH = os.path.join("data", "processed", "orders_model.csv")
SEGMENTER_PATH = os.path.join("models", "segmenter.pkl")

SEGMENT_COLS = ["orders_last_90d", "avg_order_value_inr", "customer_tenure_days"]


def build_customer_table(orders_features: pd.DataFrame) -> pd.DataFrame:
    """Aggregate orders_features to one row per unique customer_id (1,048 rows)."""
    cust = (
        orders_features.groupby("customer_id", as_index=False)[SEGMENT_COLS]
        .first()
        .sort_values("customer_id")
        .reset_index(drop=True)
    )
    return cust


def evaluate_k_range(
    scaled_X: np.ndarray, k_values: range = range(2, 7), random_state: int = 42
) -> pd.DataFrame:
    """Run K-Means for each K and record inertia and silhouette score."""
    rows = []
    for k in k_values:
        km = KMeans(n_clusters=k, random_state=random_state, n_init=10)
        labels = km.fit_predict(scaled_X)
        sil = float(silhouette_score(scaled_X, labels))
        rows.append({"k": k, "inertia": float(km.inertia_), "silhouette_score": sil})
    return pd.DataFrame(rows)


def name_segments(profile_df: pd.DataFrame) -> dict[int, str]:
    """Assign short, intuitive business names to segments based on cluster means."""
    names: dict[int, str] = {}
    # Highest avg_order_value_inr -> High-Value Regulars
    hv_seg = int(profile_df.sort_values("mean_avg_order_value_inr", ascending=False).iloc[0]["segment"])
    # Highest orders_last_90d among remaining -> Frequent Loyalists
    rem = profile_df[profile_df["segment"] != hv_seg]
    freq_seg = int(rem.sort_values("mean_orders_last_90d", ascending=False).iloc[0]["segment"])
    for seg in profile_df["segment"].astype(int).tolist():
        if seg == hv_seg:
            names[seg] = "High-Value Regulars"
        elif seg == freq_seg:
            names[seg] = "Frequent Loyalists"
        else:
            names[seg] = "New / Occasional"
    return names


def run_segmentation(chosen_k: int = 3, random_state: int = 42) -> dict[str, Any]:
    """Evaluate K=2..6, fit final K-Means, save artifacts, and return summary dict."""
    os.makedirs(os.path.dirname(CUSTOMER_SEGMENTS_PATH), exist_ok=True)
    os.makedirs(os.path.dirname(SEGMENTER_PATH), exist_ok=True)

    orders_feat = pd.read_csv(FEATURES_PATH)
    cust_df = build_customer_table(orders_feat)

    scaler = StandardScaler()
    scaled_X = scaler.fit_transform(cust_df[SEGMENT_COLS])

    k_eval = evaluate_k_range(scaled_X, k_values=range(2, 7), random_state=random_state)

    final_km = KMeans(n_clusters=chosen_k, random_state=random_state, n_init=10)
    cust_df["segment"] = final_km.fit_predict(scaled_X).astype(int)

    # Save scaler + kmeans bundle
    joblib.dump(
        {"scaler": scaler, "kmeans": final_km, "columns": SEGMENT_COLS, "chosen_k": chosen_k},
        SEGMENTER_PATH,
    )

    # Save customer -> segment mapping
    cust_map = cust_df[["customer_id", "segment"]].copy()
    cust_map.to_csv(CUSTOMER_SEGMENTS_PATH, index=False)

    # Join segment onto orders_features
    orders_model = orders_feat.merge(cust_map, on="customer_id", how="left")
    assert orders_model["segment"].isna().sum() == 0, "Missing segment after join!"
    orders_model["segment"] = orders_model["segment"].astype(int)
    orders_model.to_csv(ORDERS_MODEL_PATH, index=False)

    # Profile table
    order_refund = (
        orders_model.groupby("segment")["refund_requested"]
        .agg(orders="count", refunds="sum", order_refund_rate_pct=lambda x: float(x.mean() * 100))
        .reset_index()
    )
    cust_profile = (
        cust_df.groupby("segment")
        .agg(
            n_customers=("customer_id", "count"),
            mean_orders_last_90d=("orders_last_90d", "mean"),
            mean_avg_order_value_inr=("avg_order_value_inr", "mean"),
            mean_customer_tenure_days=("customer_tenure_days", "mean"),
        )
        .reset_index()
        .merge(order_refund, on="segment", how="left")
    )
    seg_names = name_segments(cust_profile)
    cust_profile["business_name"] = cust_profile["segment"].map(seg_names)

    return {
        "n_customers": len(cust_df),
        "chosen_k": chosen_k,
        "k_eval": k_eval,
        "profile": cust_profile,
        "segment_names": seg_names,
        "orders_model_shape": orders_model.shape,
    }


def lookup_or_assign_segment(order_row: dict[str, Any]) -> int:
    """Return segment for a customer_id from customer_segments.csv, falling back to segmenter.pkl."""
    cust_id = str(order_row.get("customer_id", ""))
    if os.path.exists(CUSTOMER_SEGMENTS_PATH):
        seg_df = pd.read_csv(CUSTOMER_SEGMENTS_PATH)
        match = seg_df.loc[seg_df["customer_id"] == cust_id, "segment"]
        if len(match) > 0:
            return int(match.iloc[0])

    bundle = joblib.load(SEGMENTER_PATH)
    vals = pd.DataFrame([{col: float(order_row[col]) for col in bundle["columns"]}])
    scaled = bundle["scaler"].transform(vals)
    return int(bundle["kmeans"].predict(scaled)[0])


if __name__ == "__main__":
    res = run_segmentation(chosen_k=3)
    print(f"Customers segmented: {res['n_customers']}")
    print(f"orders_model shape: {res['orders_model_shape']}")
    print("\nK evaluation:")
    print(res["k_eval"].to_string(index=False))
    print("\nSegment profile:")
    print(res["profile"].to_string(index=False))
