# API Request Log & Batch vs Real-Time Benchmark

## 1. Local Server Start Command

```bash
uvicorn app:app --host 127.0.0.1 --port 8000
```

(Runs strictly on localhost; with Hugging Face model cached locally, set `HF_HUB_OFFLINE=1` to run completely offline.)

## 2. Health Check (`GET /health`)

HTTP `200` — **`1.28 ms`**

```json
{
  "status": "ok",
  "model_version": "v2",
  "risk_threshold": 0.2
}
```

## 3. `POST /predict-risk` (3 Requests Including 1 Rejection)

### Valid High-Delay Order (ORD000266) (Call 1 — HTTP `200`, **`161.47 ms`**)

**Request**:
```json
{
  "order_id": "ORD000266",
  "customer_id": "C0861",
  "order_date": "2026-05-08",
  "order_hour": 22,
  "city": "Bengaluru",
  "city_tier": "Metro",
  "cuisine_category": "North Indian",
  "membership_level": "Gold",
  "payment_mode": "UPI",
  "weather": "Clear",
  "items_count": 2,
  "order_value_inr": 406,
  "delivery_distance_km": 2.5,
  "promised_eta_min": 30,
  "actual_delivery_min": 134,
  "restaurant_rating": 3.7,
  "customer_age": 35.0,
  "customer_tenure_days": 899,
  "orders_last_90d": 15,
  "avg_order_value_inr": 338,
  "is_high_value_order": false
}
```

**Response**:
```json
{
  "order_id": "ORD000266",
  "risk_probability": 0.718368,
  "threshold": 0.2,
  "high_risk": true,
  "model_version": "v2"
}
```

### Valid On-Time Order (ORD000002) (Call 2 — HTTP `200`, **`19.46 ms`**)

**Request**:
```json
{
  "order_id": "ORD000002",
  "customer_id": "C0973",
  "order_date": "2026-06-02",
  "order_hour": 16,
  "city": "Hyderabad",
  "city_tier": "Metro",
  "cuisine_category": "Fast Food",
  "membership_level": "Silver",
  "payment_mode": "UPI",
  "weather": "Rain",
  "items_count": 6,
  "order_value_inr": 688,
  "delivery_distance_km": 3.5,
  "promised_eta_min": 29,
  "actual_delivery_min": 37,
  "restaurant_rating": 3.2,
  "customer_age": 26.0,
  "customer_tenure_days": 347,
  "orders_last_90d": 8,
  "avg_order_value_inr": 811,
  "is_high_value_order": false
}
```

**Response**:
```json
{
  "order_id": "ORD000002",
  "risk_probability": 0.092658,
  "threshold": 0.2,
  "high_risk": false,
  "model_version": "v2"
}
```

### Invalid Payload Rejection (Call 3 — HTTP `422`, **`1.60 ms`**)

**Request**:
```json
{
  "order_id": "ORD000266",
  "customer_id": "C0001",
  "items_count": -5,
  "order_value_inr": -100
}
```

**Response**:
```json
{
  "detail": [
    {
      "type": "missing",
      "loc": [
        "body",
        "order_date"
      ],
      "msg": "Field required",
      "input": {
        "order_id": "ORD000266",
        "customer_id": "C0001",
        "items_count": -5,
        "order_value_inr": -100
      }
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "order_hour"
      ],
      "msg": "Field required",
      "input": {
        "order_id": "ORD000266",
        "customer_id": "C0001",
        "items_count": -5,
        "order_value_inr": -100
      }
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "city"
      ],
      "msg": "Field required",
      "input": {
        "order_id": "ORD000266",
        "customer_id": "C0001",
        "items_count": -5,
        "order_value_inr": -100
      }
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "city_tier"
      ],
      "msg": "Field required",
      "input": {
        "order_id": "ORD000266",
        "customer_id": "C0001",
        "items_count": -5,
        "order_value_inr": -100
      }
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "cuisine_category"
      ],
      "msg": "Field required",
      "input": {
        "order_id": "ORD000266",
        "customer_id": "C0001",
        "items_count": -5,
        "order_value_inr": -100
      }
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "membership_level"
      ],
      "msg": "Field required",
      "input": {
        "order_id": "ORD000266",
        "customer_id": "C0001",
        "items_count": -5,
        "order_value_inr": -100
      }
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "payment_mode"
      ],
      "msg": "Field required",
      "input": {
        "order_id": "ORD000266",
        "customer_id": "C0001",
        "items_count": -5,
        "order_value_inr": -100
      }
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "weather"
      ],
      "msg": "Field required",
      "input": {
        "order_id": "ORD000266",
        "customer_id": "C0001",
        "items_count": -5,
        "order_value_inr": -100
      }
    },
    {
      "type": "greater_than_equal",
      "loc": [
        "body",
        "items_count"
      ],
      "msg": "Input should be greater than or equal to 1",
      "input": -5,
      "ctx": {
        "ge": 1
      }
    },
    {
      "type": "greater_than",
      "loc": [
        "body",
        "order_value_inr"
      ],
      "msg": "Input should be greater than 0",
      "input": -100,
      "ctx": {
        "gt": 0.0
      }
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "delivery_distance_km"
      ],
      "msg": "Field required",
      "input": {
        "order_id": "ORD000266",
        "customer_id": "C0001",
        "items_count": -5,
        "order_value_inr": -100
      }
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "promised_eta_min"
      ],
      "msg": "Field required",
      "input": {
        "order_id": "ORD000266",
        "customer_id": "C0001",
        "items_count": -5,
        "order_value_inr": -100
      }
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "actual_delivery_min"
      ],
      "msg": "Field required",
      "input": {
        "order_id": "ORD000266",
        "customer_id": "C0001",
        "items_count": -5,
        "order_value_inr": -100
      }
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "restaurant_rating"
      ],
      "msg": "Field required",
      "input": {
        "order_id": "ORD000266",
        "customer_id": "C0001",
        "items_count": -5,
        "order_value_inr": -100
      }
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "customer_age"
      ],
      "msg": "Field required",
      "input": {
        "order_id": "ORD000266",
        "customer_id": "C0001",
        "items_count": -5,
        "order_value_inr": -100
      }
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "customer_tenure_days"
      ],
      "msg": "Field required",
      "input": {
        "order_id": "ORD000266",
        "customer_id": "C0001",
        "items_count": -5,
        "order_value_inr": -100
      }
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "orders_last_90d"
      ],
      "msg": "Field required",
      "input": {
        "order_id": "ORD000266",
        "customer_id": "C0001",
        "items_count": -5,
        "order_value_inr": -100
      }
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "avg_order_value_inr"
      ],
      "msg": "Field required",
      "input": {
        "order_id": "ORD000266",
        "customer_id": "C0001",
        "items_count": -5,
        "order_value_inr": -100
      }
    }
  ]
}
```


## 4. `POST /triage` (3 Requests Including 1 Rejection)

### Valid Late-Delivery Ticket (Call 1 — HTTP `200`, **`12.01 ms`**)

**Request**:
```json
{
  "ticket_text": "my order is very late and rider is stuck"
}
```

**Response**:
```json
{
  "category": "late_delivery",
  "confidence": 0.997348
}
```

### Valid Payment-Failure Ticket (Call 2 — HTTP `200`, **`11.46 ms`**)

**Request**:
```json
{
  "ticket_text": "UPI debited twice but order was not confirmed"
}
```

**Response**:
```json
{
  "category": "payment_failure",
  "confidence": 0.981391
}
```

### Invalid Empty Ticket Rejection (Call 3 — HTTP `422`, **`1.18 ms`**)

**Request**:
```json
{
  "ticket_text": "  "
}
```

**Response**:
```json
{
  "detail": [
    {
      "type": "string_too_short",
      "loc": [
        "body",
        "ticket_text"
      ],
      "msg": "String should have at least 3 characters",
      "input": "  ",
      "ctx": {
        "min_length": 3
      }
    }
  ]
}
```


## 5. `POST /ask` (3 Requests Including 1 Rejection)

### Valid Order-Delay Agent Query (Call 1 — HTTP `200`, **`47.03 ms`**)

**Request**:
```json
{
  "message": "ORD000266 was very late, what do I get?",
  "session_id": "demo-1"
}
```

**Response**:
```json
{
  "session_id": "demo-1",
  "answer": "Order ORD000266 had a promised ETA of 30 min and actual delivery of 134 min (delay 104 min). Under late delivery compensation, you receive INR 100 wallet credit automatically within 24 hours. Refund risk is 0.7184 (high risk). [P01]",
  "trace": [
    {
      "thought": "Perceived={'raw_text': 'ORD000266 was very late, what do I get?', 'order_ids_found': ['ORD000266'], 'category': 'late_delivery', 'confidence': 0.7399}. Order ID 'ORD000266' (explicit in message); calling get_order_details first to verify existence.",
      "action": "get_order_details",
      "action_input": "ORD000266",
      "observation": {
        "order_id": "ORD000266",
        "city": "Bengaluru",
        "payment_mode": "UPI",
        "promised_eta_min": 30,
        "actual_delivery_min": 134,
        "delay_min": 104,
        "order_value_inr": 406,
        "membership_level": "Gold"
      }
    },
    {
      "thought": "Order ORD000266 found (delay 104 min); applying policy P01 via check_delay_compensation.",
      "action": "check_delay_compensation",
      "action_input": "ORD000266",
      "observation": {
        "order_id": "ORD000266",
        "promised_eta_min": 30,
        "actual_delivery_min": 134,
        "delay_min": 104,
        "compensation_inr": 100,
        "policy_id": "P01"
      }
    },
    {
      "thought": "Order ORD000266 verified; running refund-risk model via predict_refund_risk to flag high-risk orders for human review.",
      "action": "predict_refund_risk",
      "action_input": "ORD000266",
      "observation": {
        "order_id": "ORD000266",
        "risk_probability": 0.7184,
        "threshold": 0.2,
        "high_risk": true
      }
    }
  ],
  "tools_called": [
    "get_order_details",
    "check_delay_compensation",
    "predict_refund_risk"
  ]
}
```

### Valid Policy Agent Query (Call 2 — HTTP `200`, **`24.63 ms`**)

**Request**:
```json
{
  "message": "How long does a card refund take?",
  "session_id": "demo-1"
}
```

**Response**:
```json
{
  "session_id": "demo-1",
  "answer": "Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02]",
  "trace": [
    {
      "thought": "Perceived={'raw_text': 'How long does a card refund take?', 'order_ids_found': [], 'category': 'refund_status', 'confidence': 0.9751}. No order ID provided and message is a care/policy query (class='refund_status'); retrieving policies via search_policy.",
      "action": "search_policy",
      "action_input": "How long does a card refund take?",
      "observation": [
        {
          "id": "P02",
          "policy_id": "P02",
          "text": "## P02 - Refund Timelines\nApproved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed.",
          "score": 0.7221833686543748
        },
        {
          "id": "P01",
          "policy_id": "P01",
          "text": "## P01 - Late Delivery Compensation\nWhen an order arrives 30 minutes or more after the promised ETA, the customer receives a 50 INR wallet credit. When it arrives 60 minutes or more after the promised ETA, the credit is 100 INR. Credits are added automatically within 24 hours and do not need a request.",
          "score": 0.3789564044010522
        },
        {
          "id": "P05",
          "policy_id": "P05",
          "text": "## P05 - Failed Payments with Amount Deducted\nIf money is deducted but the order is not confirmed, the amount is reversed automatically within 48 hours. If the reversal has not appeared after 48 hours, the customer should contact care with the transaction reference.",
          "score": 0.37238785663205326
        }
      ]
    }
  ],
  "tools_called": [
    "search_policy"
  ]
}
```

### Invalid Empty Message Rejection (Call 3 — HTTP `422`, **`1.67 ms`**)

**Request**:
```json
{
  "message": "   ",
  "session_id": "demo-1"
}
```

**Response**:
```json
{
  "detail": "message must not be empty or whitespace."
}
```


## 6. Batch vs Real-Time Prediction Benchmark (`src/predict.py`)

| Mode | Workload | Total Time (ms) | Average Time per Order (ms) |
| --- | --- | --- | --- |
| Real-time (`predict_one`) | 100 sequential single-order calls | 844.64 | 8.4464 |
| Batch (`predict_batch`) | 1 vectorized call over all 4000 orders | 34.10 | 0.0085 |

**Speedup factor (per order)**: Batch scoring is **`990.7x` faster per order** than single-record scoring because pandas feature creation, segment mapping, and XGBoost inference run once in a vectorized pass instead of 100 separate Python call overheads.

**Consistency verification (20 orders)**:
- Max absolute difference between `predict_one` and **in-memory** `predict_batch`: **`0.00e+00`** (threshold `< 1e-9` — PASS).
- Max absolute difference after writing and re-reading `data/processed/batch_predictions.csv`: **`0.00e+00`** (threshold `< 1e-6` — PASS).

### Which Mode I Use for Each Care Use Case

I would use **batch mode (`predict_batch`)** for nightly or hourly proactive-outreach lists (for example, scoring all 4,000+ recent orders to queue high-risk deliveries for morning care review or weekly operations reporting), because vectorized scoring is orders of magnitude cheaper and faster per order. I would use **real-time mode (`predict_one` via `POST /predict-risk`)** during live customer chat or inside the `/ask` care agent whenever a single order arrives with a delay complaint, because the customer and agent need an immediate risk probability in milliseconds without scanning the full table.
