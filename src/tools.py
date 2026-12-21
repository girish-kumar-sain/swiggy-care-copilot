"""Part E: Four plain Python agent tools wrapping data, policy P01, refund-risk model, and RAG.

How I explain this file:
Every action my care agent can take lives here as a plain Python function returning a dict:
1. get_order_details(order_id)        -> looks up an order in orders_clean.csv (Part A)
2. check_delay_compensation(order_id) -> applies Policy P01 strictly (30m=50, 60m=100 INR)
3. predict_refund_risk(order_id)      -> scores refund risk with model_v2.pkl (Part B)
4. search_policy(query)               -> retrieves top-3 handbook policies (Part D)
For malformed IDs (not ORD + 6 digits) or unknown IDs, I return {"error": ...} instead of raising
so the agent can handle errors gracefully and refuse politely.
"""
from __future__ import annotations

import os
import re
from typing import Any

import pandas as pd

from src.data import CLEAN_ORDERS_PATH
from src.predict import RISK_THRESHOLD, predict_one
from src.rag import retrieve

# I enforce the strict order ID pattern: "ORD" followed by exactly 6 digits.
ORDER_ID_RE = re.compile(r"^ORD\d{6}$")

# I cache orders_clean.csv in memory so repeated tool calls do not re-read disk.
_ORDERS_DF_CACHE: pd.DataFrame | None = None


def _load_orders_clean() -> pd.DataFrame:
    global _ORDERS_DF_CACHE
    if _ORDERS_DF_CACHE is None:
        if not os.path.exists(CLEAN_ORDERS_PATH):
            raise FileNotFoundError(f"Cleaned orders not found at {CLEAN_ORDERS_PATH}")
        _ORDERS_DF_CACHE = pd.read_csv(CLEAN_ORDERS_PATH)
    return _ORDERS_DF_CACHE


def _validate_order_id(order_id: str) -> str | None:
    # I return an error message string when invalid, or None when valid.
    if not isinstance(order_id, str):
        return "Order ID must be a string."
    cleaned = order_id.strip().upper()
    if not ORDER_ID_RE.match(cleaned):
        return f"Malformed order ID '{order_id}'. Expected ORD followed by exactly 6 digits (e.g. ORD000266)."
    return None


def _fetch_order_row(order_id: str) -> tuple[dict[str, Any] | None, str | None]:
    # Shared helper: validate format first, then look up the normalized ID in orders_clean.csv.
    err = _validate_order_id(order_id)
    if err:
        return None, err
    norm_id = order_id.strip().upper()
    df = _load_orders_clean()
    matches = df.loc[df["order_id"].astype(str).str.upper() == norm_id]
    if matches.empty:
        return None, f"Order '{norm_id}' was not found in the orders database."
    return matches.iloc[0].to_dict(), None


def get_order_details(order_id: str) -> dict[str, Any]:
    """Look up a cleaned order by ID and return key delivery, payment, and membership fields.

    Returns ``{"error": ...}`` if the ID is malformed (not ``ORD`` + 6 digits) or not found.
    """
    row, err = _fetch_order_row(order_id)
    if err or row is None:
        return {"error": err or "Order lookup failed."}
    promised = int(row["promised_eta_min"])
    actual = int(row["actual_delivery_min"])
    return {
        "order_id": str(row["order_id"]),
        "city": str(row["city"]),
        "payment_mode": str(row["payment_mode"]),
        "promised_eta_min": promised,
        "actual_delivery_min": actual,
        "delay_min": int(actual - promised),
        "order_value_inr": int(row["order_value_inr"]),
        "membership_level": str(row["membership_level"]),
    }


def check_delay_compensation(order_id: str) -> dict[str, Any]:
    """Apply policy P01 exactly to compute late-delivery wallet compensation in INR.

    Policy P01: delay >= 60 min -> INR 100; delay >= 30 min -> INR 50; otherwise INR 0.
    Returns ``{"error": ...}`` if the order ID is malformed or not found.
    """
    details = get_order_details(order_id)
    if "error" in details:
        return details
    delay = int(details["delay_min"])
    # I check the >= 60 tier BEFORE >= 30 so 60+ min orders receive INR 100 instead of INR 50.
    if delay >= 60:
        amount = 100
    elif delay >= 30:
        amount = 50
    else:
        amount = 0
    return {
        "order_id": details["order_id"],
        "promised_eta_min": details["promised_eta_min"],
        "actual_delivery_min": details["actual_delivery_min"],
        "delay_min": delay,
        "compensation_inr": amount,
        "policy_id": "P01",
    }


def predict_refund_risk(order_id: str) -> dict[str, Any]:
    """Predict refund probability for an order using Part A features and models/model_v2.pkl.

    Returns ``{"error": ...}`` if the order ID is malformed or not found.
    """
    row, err = _fetch_order_row(order_id)
    if err or row is None:
        return {"error": err or "Order lookup failed."}
    # I drop the target column before calling predict_one so inference matches real production inputs.
    order_dict = {k: v for k, v in row.items() if k != "refund_requested"}
    prob = float(predict_one(order_dict, version="v2"))
    return {
        "order_id": str(row["order_id"]),
        "risk_probability": round(prob, 4),
        "threshold": float(RISK_THRESHOLD),
        "high_risk": bool(prob >= RISK_THRESHOLD),
    }


def search_policy(query: str) -> dict[str, Any]:
    """Retrieve the top-3 matching care policy sections for a natural-language query."""
    if not isinstance(query, str) or not query.strip():
        return {"error": "Policy search query must not be empty."}
    results = retrieve(query, k=3)
    return {"query": query, "results": results}
