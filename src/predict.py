"""Parts B and F: Model loading, feature matrix alignment, real-time and batch prediction.

How I explain this file:
This module is the shared inference bridge between training (Part B), the care agent (Part E),
and the FastAPI server (Part F). I expose load_model("v1"|"v2"), predict_one(order_dict) for
live single-order scoring, and predict_batch(input_csv, output_csv) for vectorized scoring of
4,000+ orders at once. Both paths call the exact same feature and matrix helpers so their
in-memory probabilities match to 0.00e+00.
"""
from __future__ import annotations

import json
import os
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.features import DISTANCE_BAND_LABELS, build_features
from src.segments import CUSTOMER_SEGMENTS_PATH

MODEL_V1_PATH = os.path.join("models", "model_v1.pkl")
MODEL_V2_PATH = os.path.join("models", "model_v2.pkl")
MODEL_META_PATH = os.path.join("models", "model_meta.json")
SEGMENTER_PATH = os.path.join("models", "segmenter.pkl")

# I set this to the cheapest decision threshold found in Part B task 6 (INR 15 FP / INR 120 FN).
RISK_THRESHOLD: float = 0.2

SEGMENT_IDS = [0, 1, 2]

# I cache loaded models, metadata, and customer segments in memory so real-time calls stay fast.
_MODEL_CACHE: dict[str, Any] = {}
_SEG_MAP_CACHE: dict[str, int] | None = None
_META_CACHE: dict[str, Any] | None = None
_SEGMENTER_CACHE: dict[str, Any] | None = None


def prepare_model_matrix(
    df_with_segment: pd.DataFrame,
    segment_ids: list[int] | None = None,
    feature_columns: list[str] | None = None,
) -> pd.DataFrame:
    """Convert feature DataFrame (containing ``segment`` and ``distance_band``) to numeric matrix."""
    seg_ids = segment_ids if segment_ids is not None else SEGMENT_IDS
    out = df_with_segment.copy()

    # I one-hot encode distance_band using the fixed label list from src/features.py.
    for label in DISTANCE_BAND_LABELS:
        out[f"distance_band_{label}"] = (out["distance_band"].astype(str) == label).astype(int)

    # I one-hot encode the K-Means segment IDs (segment_0, segment_1, segment_2).
    for seg_id in seg_ids:
        out[f"segment_{seg_id}"] = (out["segment"].astype(int) == seg_id).astype(int)

    # I convert boolean high-value flag to 0/1 int for scikit-learn / XGBoost compatibility.
    if "is_high_value_order" in out.columns:
        out["is_high_value_order"] = out["is_high_value_order"].astype(int)

    # I drop IDs, target, and raw string columns so only numeric features enter the model.
    drop_cols = [
        "order_id",
        "customer_id",
        "refund_requested",
        "distance_band",
        "segment",
    ]
    out = out.drop(columns=[c for c in drop_cols if c in out.columns])

    # At inference time I enforce the exact training column order stored in models/model_meta.json.
    if feature_columns is not None:
        for col in feature_columns:
            if col not in out.columns:
                out[col] = 0
        out = out[feature_columns]

    return out.astype(float)


def _get_meta() -> dict[str, Any]:
    # I lazy-load and cache feature_columns, segment_ids, and IQR fences from model_meta.json.
    global _META_CACHE
    if _META_CACHE is None:
        with open(MODEL_META_PATH, "r", encoding="utf-8") as f:
            _META_CACHE = json.load(f)
    return _META_CACHE


def _get_segment_map() -> dict[str, int]:
    # I load customer_segments.csv once into a Python dict for O(1) lookups during predict_one.
    global _SEG_MAP_CACHE
    if _SEG_MAP_CACHE is None:
        seg_df = pd.read_csv(CUSTOMER_SEGMENTS_PATH)
        _SEG_MAP_CACHE = dict(zip(seg_df["customer_id"].astype(str), seg_df["segment"].astype(int)))
    return _SEG_MAP_CACHE


def _lookup_segment_fast(order_dict: dict[str, Any]) -> int:
    # Known customer -> instant dict lookup; brand-new customer -> scale & predict with segmenter.pkl.
    global _SEGMENTER_CACHE
    seg_map = _get_segment_map()
    cust_id = str(order_dict.get("customer_id", ""))
    if cust_id in seg_map:
        return seg_map[cust_id]
    if _SEGMENTER_CACHE is None:
        _SEGMENTER_CACHE = joblib.load(SEGMENTER_PATH)
    vals = pd.DataFrame([{col: float(order_dict[col]) for col in _SEGMENTER_CACHE["columns"]}])
    scaled = _SEGMENTER_CACHE["scaler"].transform(vals)
    return int(_SEGMENTER_CACHE["kmeans"].predict(scaled)[0])


def clear_caches() -> None:
    """Clear in-memory caches (useful after retraining models)."""
    global _SEG_MAP_CACHE, _META_CACHE, _SEGMENTER_CACHE
    _MODEL_CACHE.clear()
    _SEG_MAP_CACHE = None
    _META_CACHE = None
    _SEGMENTER_CACHE = None


def load_model(version: str = "v2") -> Any:
    """Load a serialized refund-risk model pipeline by version ('v1' or 'v2')."""
    v = version.lower().strip()
    if v in _MODEL_CACHE:
        return _MODEL_CACHE[v]
    if v == "v1":
        path = MODEL_V1_PATH
    elif v == "v2":
        path = MODEL_V2_PATH
    else:
        raise ValueError(f"Unknown model version '{version}'. Expected 'v1' or 'v2'.")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model file not found: {path}")
    # I deserialize the scikit-learn Pipeline saved by joblib and cache it for reuse.
    model = joblib.load(path)
    _MODEL_CACHE[v] = model
    return model


def _ensure_high_value_flag(df: pd.DataFrame) -> pd.DataFrame:
    # If an API payload omits is_high_value_order, I compute it using the training IQR fences
    # saved in model_meta.json instead of recomputing IQR on a 1-row DataFrame.
    if "is_high_value_order" not in df.columns:
        meta = _get_meta()
        lo = float(meta["order_value_lower_fence"])
        hi = float(meta["order_value_upper_fence"])
        df = df.copy()
        df["is_high_value_order"] = (df["order_value_inr"] < lo) | (df["order_value_inr"] > hi)
    return df


def predict_one(order_dict: dict[str, Any], version: str = "v2") -> float:
    """Predict refund probability for a single cleaned order dictionary."""
    # Real-time path: wrap 1 dict into a 1-row DataFrame, run the exact Part A feature builder,
    # look up the segment, align columns, and return P(refund_requested = 1).
    meta = _get_meta()
    model = load_model(version)

    row_df = pd.DataFrame([order_dict])
    row_df = _ensure_high_value_flag(row_df)
    feat_df = build_features(row_df)
    feat_df["segment"] = _lookup_segment_fast(order_dict)

    X = prepare_model_matrix(
        feat_df,
        segment_ids=meta["segment_ids"],
        feature_columns=meta["feature_columns"],
    )
    prob = float(model.predict_proba(X)[0, 1])
    return prob


def predict_batch(
    input_csv: str,
    output_csv: str | None = None,
    version: str = "v2",
) -> pd.DataFrame:
    """Predict refund probabilities and risk flags for a CSV of cleaned orders.

    Returns a DataFrame with columns ``order_id``, ``risk_probability``, and ``high_risk``.
    If ``output_csv`` is provided, writes the result CSV to disk.
    """
    # Batch path: process the whole CSV in one vectorized pass (~900x faster per order).
    meta = _get_meta()
    model = load_model(version)
    seg_map = _get_segment_map()

    df = pd.read_csv(input_csv)
    df = _ensure_high_value_flag(df)
    feat_df = build_features(df)

    # I map known customer IDs vectorized; any unseen customer falls back to segmenter.pkl.
    mapped = feat_df["customer_id"].astype(str).map(seg_map)
    if mapped.isna().any():
        global _SEGMENTER_CACHE
        if _SEGMENTER_CACHE is None:
            _SEGMENTER_CACHE = joblib.load(SEGMENTER_PATH)
        missing_mask = mapped.isna()
        cols = _SEGMENTER_CACHE["columns"]
        vals = df.loc[missing_mask, cols].astype(float)
        scaled = _SEGMENTER_CACHE["scaler"].transform(vals)
        mapped.loc[missing_mask] = _SEGMENTER_CACHE["kmeans"].predict(scaled)
    feat_df["segment"] = mapped.astype(int)

    X = prepare_model_matrix(
        feat_df,
        segment_ids=meta["segment_ids"],
        feature_columns=meta["feature_columns"],
    )
    probs = model.predict_proba(X)[:, 1].astype(float)
    flags = probs >= RISK_THRESHOLD

    result = pd.DataFrame(
        {
            "order_id": df["order_id"].astype(str),
            "risk_probability": probs,
            "high_risk": flags.astype(bool),
        }
    )

    if output_csv:
        parent = os.path.dirname(output_csv)
        if parent:
            os.makedirs(parent, exist_ok=True)
        result.to_csv(output_csv, index=False)

    return result
