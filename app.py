"""Part F: FastAPI serving layer for Swiggy Care Copilot (localhost only).

How I explain this file:
This is the thin web layer that exposes my whole copilot on localhost:8000:
- GET  /             -> serves my styled local web UI (static/index.html)
- GET  /health       -> returns API health, active model version (v2), and RISK_THRESHOLD (0.2)
- POST /predict-risk -> validates an order via Pydantic and scores refund risk with predict_one()
- POST /triage       -> classifies incoming ticket text into 1 of 6 queues via classify_ticket()
- POST /ask          -> runs my care agent with one persistent Memory instance per session_id
Invalid payloads are rejected cleanly with HTTP 422 instead of crashing the server.
"""
from __future__ import annotations

from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from src.agent import run_agent
from src.memory import Memory
from src.predict import RISK_THRESHOLD, predict_one
from src.text import classify_ticket

# I serve the tuned XGBoost champion (models/model_v2.pkl).
MODEL_VERSION = "v2"

app = FastAPI(
    title="Swiggy Care Copilot API",
    description="Local API serving refund-risk scoring, ticket triage, and the policy-grounded care agent.",
    version="1.0.0",
)

# I keep an in-memory dictionary mapping each session_id to its own Memory object
# so separate users/conversations never mix buffer, key_facts, or vector recall.
SESSIONS: dict[str, Memory] = {}


# --- Pydantic request & response schemas (automatic validation -> HTTP 422 on bad input) ---

class PredictRiskRequest(BaseModel):
    """Cleaned-order fields required by predict_one (all except refund_requested)."""

    order_id: str = Field(..., min_length=1)
    customer_id: str = Field(..., min_length=1)
    order_date: str = Field(..., min_length=8)
    order_hour: int = Field(..., ge=0, le=23)
    city: str = Field(..., min_length=1)
    city_tier: str = Field(..., pattern=r"^(Metro|Tier-2)$")
    cuisine_category: str = Field(..., min_length=1)
    membership_level: str = Field(..., pattern=r"^(Basic|Silver|Gold)$")
    payment_mode: str = Field(..., pattern=r"^(UPI|Card|Cash on Delivery|Wallet)$")
    weather: str = Field(..., pattern=r"^(Clear|Rain)$")
    items_count: int = Field(..., ge=1)
    order_value_inr: float = Field(..., gt=0)
    delivery_distance_km: float = Field(..., ge=0)
    promised_eta_min: int = Field(..., gt=0)
    actual_delivery_min: int = Field(..., gt=0)
    restaurant_rating: float = Field(..., ge=1.0, le=5.0)
    customer_age: float = Field(..., ge=18.0, le=100.0)
    customer_tenure_days: int = Field(..., ge=0)
    orders_last_90d: int = Field(..., ge=0)
    avg_order_value_inr: float = Field(..., gt=0)
    # Optional: if omitted, src/predict.py computes it from the training IQR fences in model_meta.json.
    is_high_value_order: bool | None = None


class PredictRiskResponse(BaseModel):
    order_id: str
    risk_probability: float
    threshold: float
    high_risk: bool
    model_version: str


class TriageRequest(BaseModel):
    ticket_text: str = Field(..., min_length=3)


class TriageResponse(BaseModel):
    category: str
    confidence: float


class AskRequest(BaseModel):
    message: str = Field(..., min_length=1)
    session_id: str = Field(..., min_length=1)


class AskResponse(BaseModel):
    session_id: str
    answer: str
    trace: list[dict[str, Any]]
    tools_called: list[str]


# --- API Endpoints ---

@app.get("/", include_in_schema=False)
def root_ui() -> FileResponse:
    """Serve the interactive local web UI for Swiggy Care Copilot."""
    return FileResponse("static/index.html")


@app.get("/health")
def health() -> dict[str, Any]:
    """Return service health and active model version."""
    return {
        "status": "ok",
        "model_version": MODEL_VERSION,
        "risk_threshold": RISK_THRESHOLD,
    }


@app.post("/predict-risk", response_model=PredictRiskResponse)
def predict_risk_endpoint(payload: PredictRiskRequest) -> PredictRiskResponse:
    """Score a single cleaned order for refund risk using the active model."""
    order_dict = payload.model_dump()
    # If the caller leaves is_high_value_order as None, I pop it so predict_one fills it from model_meta.json.
    if order_dict.get("is_high_value_order") is None:
        order_dict.pop("is_high_value_order", None)
    try:
        prob = predict_one(order_dict, version=MODEL_VERSION)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Prediction failed: {exc}") from exc

    return PredictRiskResponse(
        order_id=payload.order_id,
        risk_probability=round(float(prob), 6),
        threshold=float(RISK_THRESHOLD),
        high_risk=bool(prob >= RISK_THRESHOLD),
        model_version=MODEL_VERSION,
    )


@app.post("/triage", response_model=TriageResponse)
def triage_endpoint(payload: TriageRequest) -> TriageResponse:
    """Classify an incoming care ticket into one of six support queues."""
    text = payload.ticket_text.strip()
    # Even if length >= 3, whitespace-only strings (e.g. "   ") are rejected with HTTP 422.
    if not text:
        raise HTTPException(status_code=422, detail="ticket_text must not be empty or whitespace.")
    category, confidence = classify_ticket(text)
    return TriageResponse(category=category, confidence=round(float(confidence), 6))


@app.post("/ask", response_model=AskResponse)
def ask_endpoint(payload: AskRequest) -> AskResponse:
    """Run one turn of the Swiggy Care Agent with per-session Memory."""
    msg = payload.message.strip()
    sid = payload.session_id.strip()
    if not msg:
        raise HTTPException(status_code=422, detail="message must not be empty or whitespace.")
    if not sid:
        raise HTTPException(status_code=422, detail="session_id must not be empty or whitespace.")

    # I lazily create a fresh Memory instance the first time a session_id connects.
    if sid not in SESSIONS:
        SESSIONS[sid] = Memory()

    res = run_agent(msg, SESSIONS[sid])
    return AskResponse(
        session_id=sid,
        answer=res["answer"],
        trace=res["trace"],
        tools_called=res["tools_called"],
    )
