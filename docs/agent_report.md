# Care Agent Report — Tools, Reasoning Loop & Memory

## 1. Explicit Decision Rule Table (`src/agent.py:run_agent`)

Every message runs through **Perceive → Reason → Act → Observe**, recording `thought`, `action`, `action_input`, and `observation` in every trace entry.

| Priority | Condition (after Perception) | Action / Tools Called | Notes |
| --- | --- | --- | --- |
| 1 | Empty or whitespace-only message | None | Polite refusal before updating memory |
| 2 | Malformed order ID (`ORD\d+` not matching `^ORD\d{6}$`) | None | Polite refusal with format guidance |
| 3 | Recall query ("what did I ask earlier...") | Vector memory `recall(query, k=2)` | Past turn placed first in Context as `[MEMORY]` |
| 4 | Key-fact query ("which order...", "what is my name...") | `session.key_facts.get(...)` | Facts placed first in Context as `[MEMORY]` |
| 5 | Pure greeting / intro | `update_key_facts` only | Greets customer by name/city as `[MEMORY]` |
| 6 | Well-formed order ID in message, OR remembered `last_order_id` when message concerns lateness/compensation | `get_order_details` → (if found) `check_delay_compensation`, `predict_refund_risk` | If `get_order_details` returns `error`, stop immediately with **zero** other tool calls and refuse politely |
| 7 | Policy / general care question (no order ID) | `search_policy(query)` | Top-3 chunks gated by `MIN_SCORE`; returns exact refusal if below threshold |

## 2. Invalid-Input Validation Behaviour

### Malformed order ID
- **Input**: `'Where is ORD00026?'`
- **Tools called**: `[]`
- **Answer**: Sorry, 'ORD00026' is not a valid order ID. Please provide an order ID in the format ORD followed by exactly 6 digits (for example, ORD000266).
- **Trace**: `[{'thought': "Perceived={'raw_text': 'Where is ORD00026?', 'order_ids_found': ['ORD00026'], 'category': 'late_delivery', 'confidence': 0.4532}. Detected malformed order ID 'ORD00026'; validating before acting, so refusing politely with zero tool calls.", 'action': 'none', 'action_input': 'ORD00026', 'observation': "Refused: malformed order ID 'ORD00026'."}]`

### Empty / whitespace message
- **Input**: `'   '`
- **Tools called**: `[]`
- **Answer**: Please enter a message describing your order issue or policy question so I can help.
- **Trace**: `[{'thought': 'Input message is empty or whitespace-only; refusing politely with no tool calls.', 'action': 'none', 'action_input': None, 'observation': 'Refused: empty message.'}]`

### Well-formed unknown order ID
- **Input**: `'ORD999999 never reached me'`
- **Tools called**: `['get_order_details']`
- **Answer**: I checked our records and could not find order ORD999999. Please double-check the order ID and try again.
- **Trace**: `[{'thought': "Perceived={'raw_text': 'ORD999999 never reached me', 'order_ids_found': ['ORD999999'], 'category': 'late_delivery', 'confidence': 0.9707}. Order ID 'ORD999999' (explicit in message); calling get_order_details first to verify existence.", 'action': 'get_order_details', 'action_input': 'ORD999999', 'observation': {'error': "Order 'ORD999999' was not found in the orders database."}}]`


## 3. Scripted 12-Turn Session Transcript (`MAX_CONTEXT_TOKENS = 150`)

Key memory checks:
- **Turn 3** contains no order ID and is answered from remembered `key_facts["last_order_id"]` (`ORD000266`), returning delay `104` minutes and `INR 100` (`[P01]`).
- **Turn 11** is answered from `key_facts` (`ORD000266` and `Aarav`) after older turns have been dropped from the 150-token buffer view.
- **Turn 12** is answered via `vector_memory` recall of **Turn 6** (*"How do I change my registered mobile number?"*) with its cosine similarity score shown below.

### Turn 1
- **User**: Hi, I am Aarav from Pune.
- **Answer**: Hello Aarav from Pune! I have noted your details and can help with order delays, refund risks, or care policies. [MEMORY]
- **Tools called**: `None`
- **Memory component supplying answer**: `key_facts`
- **Buffer view**: `27 / 150` tokens (`2 / 2` turns kept; older turns dropped: **`False`**)
- **Recalled turns (vector memory)**: None

### Turn 2
- **User**: My order ORD000266 was very late.
- **Answer**: Order ORD000266 had a promised ETA of 30 min and actual delivery of 134 min (delay 104 min). Under late delivery compensation, you receive INR 100 wallet credit automatically within 24 hours. Refund risk is 0.7184 (high risk). [P01]
- **Tools called**: `get_order_details, check_delay_compensation, predict_refund_risk`
- **Memory component supplying answer**: `None`
- **Buffer view**: `72 / 150` tokens (`4 / 4` turns kept; older turns dropped: **`False`**)
- **Recalled turns (vector memory)**: Turn 1 (sim=0.1524): "Hi, I am Aarav from Pune."

### Turn 3
- **User**: Will I get any compensation for it?
- **Answer**: Order ORD000266 had a promised ETA of 30 min and actual delivery of 134 min (delay 104 min). Under late delivery compensation, you receive INR 100 wallet credit automatically within 24 hours. Refund risk is 0.7184 (high risk). [P01]
- **Tools called**: `get_order_details, check_delay_compensation, predict_refund_risk`
- **Memory component supplying answer**: `key_facts`
- **Buffer view**: `118 / 150` tokens (`6 / 6` turns kept; older turns dropped: **`False`**)
- **Recalled turns (vector memory)**: Turn 2 (sim=0.1132): "My order ORD000266 was very late.", Turn 1 (sim=0.0451): "Hi, I am Aarav from Pune."

### Turn 4
- **User**: Also what is the refund timeline for UPI?
- **Answer**: Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02]
- **Tools called**: `search_policy`
- **Memory component supplying answer**: `None`
- **Buffer view**: `144 / 150` tokens (`6 / 8` turns kept; older turns dropped: **`True`**)
- **Recalled turns (vector memory)**: Turn 2 (sim=0.2707): "My order ORD000266 was very late.", Turn 3 (sim=0.2178): "Will I get any compensation for it?"

### Turn 5
- **User**: Can I use two promo codes next time?
- **Answer**: Only one promo code can be applied to an order. Expired or minimum-value-not-met codes are rejected at checkout. Discounts are not combinable with wallet cashback offers. [P08]
- **Tools called**: `search_policy`
- **Memory component supplying answer**: `None`
- **Buffer view**: `134 / 150` tokens (`6 / 10` turns kept; older turns dropped: **`True`**)
- **Recalled turns (vector memory)**: Turn 2 (sim=0.2399): "My order ORD000266 was very late.", Turn 3 (sim=0.1533): "Will I get any compensation for it?"

### Turn 6
- **User**: How do I change my registered mobile number?
- **Answer**: The registered mobile number can be changed from the account settings after verifying a one-time password sent to the existing number. Accounts locked after repeated failed sign-in attempts are unlocked after identity verification. [P09]
- **Tools called**: `search_policy`
- **Memory component supplying answer**: `None`
- **Buffer view**: `130 / 150` tokens (`6 / 12` turns kept; older turns dropped: **`True`**)
- **Recalled turns (vector memory)**: Turn 5 (sim=0.2203): "Can I use two promo codes next time?", Turn 2 (sim=0.1347): "My order ORD000266 was very late."

### Turn 7
- **User**: Do Gold members get free delivery?
- **Answer**: Gold members get free delivery on orders above 199 INR and priority handling of care tickets. Membership is granted to customers with 12 or more orders in the last 90 days. [P11]
- **Tools called**: `search_policy`
- **Memory component supplying answer**: `None`
- **Buffer view**: `115 / 150` tokens (`6 / 14` turns kept; older turns dropped: **`True`**)
- **Recalled turns (vector memory)**: Turn 2 (sim=0.1921): "My order ORD000266 was very late.", Turn 3 (sim=0.1879): "Will I get any compensation for it?"

### Turn 8
- **User**: The app freezes on the cart page.
- **Answer**: For crashes, freezing or blank screens, customers should update the app to the latest version and clear its cache. If the problem continues, care logs a technical ticket and shares the ticket number. [P10]
- **Tools called**: `search_policy`
- **Memory component supplying answer**: `None`
- **Buffer view**: `148 / 150` tokens (`7 / 16` turns kept; older turns dropped: **`True`**)
- **Recalled turns (vector memory)**: Turn 2 (sim=0.1882): "My order ORD000266 was very late.", Turn 7 (sim=0.1296): "Do Gold members get free delivery?"

### Turn 9
- **User**: What is the cancellation fee after the restaurant accepts?
- **Answer**: An order can be cancelled free of charge within 60 seconds of placing it. After the restaurant accepts the order, a cancellation fee equal to 50 percent of the order value applies. Once the order is picked up it cannot be cancelled. [P07]
- **Tools called**: `search_policy`
- **Memory component supplying answer**: `None`
- **Buffer view**: `131 / 150` tokens (`6 / 18` turns kept; older turns dropped: **`True`**)
- **Recalled turns (vector memory)**: Turn 4 (sim=0.3241): "Also what is the refund timeline for UPI?", Turn 7 (sim=0.3065): "Do Gold members get free delivery?"

### Turn 10
- **User**: Is Cash on Delivery allowed for a 2500 rupee order?
- **Answer**: Cash on Delivery is available only for orders up to 2000 INR. Orders above 2000 INR must be paid online. Customers with repeated refused deliveries may lose the cash option. [P06]
- **Tools called**: `search_policy`
- **Memory component supplying answer**: `None`
- **Buffer view**: `134 / 150` tokens (`6 / 20` turns kept; older turns dropped: **`True`**)
- **Recalled turns (vector memory)**: Turn 7 (sim=0.4200): "Do Gold members get free delivery?", Turn 9 (sim=0.2303): "What is the cancellation fee after the restaurant accepts?"

### Turn 11
- **User**: Remind me which order I complained about and what is my name?
- **Answer**: From our session details, your name is Aarav, your city is Pune, and the order you complained about is ORD000266. [MEMORY]
- **Tools called**: `None`
- **Memory component supplying answer**: `key_facts`
- **Buffer view**: `126 / 150` tokens (`6 / 22` turns kept; older turns dropped: **`True`**)
- **Recalled turns (vector memory)**: Turn 2 (sim=0.4922): "My order ORD000266 was very late.", Turn 3 (sim=0.1880): "Will I get any compensation for it?"

### Turn 12
- **User**: What did I ask earlier about changing my number?
- **Answer**: In turn 6 (similarity 0.5552), you asked: "How do I change my registered mobile number?". [MEMORY]
- **Tools called**: `None`
- **Memory component supplying answer**: `vector_memory`
- **Buffer view**: `142 / 150` tokens (`7 / 24` turns kept; older turns dropped: **`True`**)
- **Recalled turns (vector memory)**: Turn 6 (sim=0.5552): "How do I change my registered mobile number?", Turn 11 (sim=0.3059): "Remind me which order I complained about and what is my name?"


## 4. Eight Single-Message Scenario Evaluation

| # | Message | Tools Called | Actual Result | Expected | Match |
| --- | --- | --- | --- | --- | --- |
| 1 | ORD000266 was delivered so late, what do I get? | `get_order_details, check_delay_compensation, predict_refund_risk` | delay 104, INR 100, [P01] | delay 104, INR 100, policy P01 | **YES** |
| 2 | Order ORD000047 arrived late | `get_order_details, check_delay_compensation, predict_refund_risk` | delay 58, INR 50, [P01] | delay 58, INR 50, policy P01 | **YES** |
| 3 | ORD000009 reached after a long wait | `get_order_details, check_delay_compensation, predict_refund_risk` | delay 30, INR 50, [P01] | delay 30, INR 50, policy P01 | **YES** |
| 4 | ORD000001 was a bit late | `get_order_details, check_delay_compensation, predict_refund_risk` | delay 29, INR 0, [P01] | delay 29, INR 0 | **YES** |
| 5 | ORD000002 was fine, just checking the status | `get_order_details, check_delay_compensation, predict_refund_risk` | delay 8, INR 0, [P01] | delay 8, INR 0 | **YES** |
| 6 | ORD999999 never reached me | `get_order_details` | I checked our records and could not find order ORD999999. Please double-check th | only get_order_details called, polite refusal | **YES** |
| 7 | Where is ORD00026? | `None` | Sorry, 'ORD00026' is not a valid order ID. Please provide an order ID in the for | no tool called, malformed ID rejected | **YES** |
| 8 | How long does a card refund take? | `search_policy` | Approved refunds go back to the original payment method. Wallet refunds are inst | search_policy used, cites P02 | **YES** |

## 5. Single Agent vs Multiple Agents

A single agent is the right design here because the Swiggy Care Copilot has a narrow, deterministic workflow with only four fast local tools, a small policy handbook, and shared session state (`Memory`). Keeping perception, validation, tool dispatch, and response generation in one loop avoids inter-agent handoff latency, duplicate prompt tokens, and debugging complexity while making every trace entry easy to audit. I would split this into multiple specialized agents only if tool count, policy complexity, or latency/risk isolation grew substantially—for example, once real external payment gateways, live rider tracking, and escalated human-approval queues are connected. In that split, a **Triage & Guardrail Agent** would validate inputs and classify intent, handing structured `{"intent", "order_id", "customer_id"}` to an **Order Resolution Agent** (order DB, P01 compensation, refund-risk model) or a **Policy Specialist Agent** (RAG over large multi-handbook docs), and finally an **Escalation/Response Agent** would merge tool outputs with customer memory into a policy-compliant reply.
