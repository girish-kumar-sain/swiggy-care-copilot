"""Part E: Single care agent implementing Perceive -> Reason -> Act -> Observe with Memory.

How I explain this file:
This is the brain that connects every earlier Part into one working assistant:
- Perceive: extracts any order ID candidate by regex and classifies intent using Part C.
- Reason: validates input first (refusing empty messages and malformed IDs with zero tool calls),
          then follows an explicit priority rule table to pick memory lookup, order tools, or RAG.
- Act: calls my plain Python tools from src/tools.py (stopping immediately if an order is not found).
- Observe: places tool/memory results into build_prompt() -> mock_llm() (Part D) and records every
           step as {thought, action, action_input, observation} in the returned trace.
"""
from __future__ import annotations

import os
import re
from typing import Any

import pandas as pd

from src.llm import MIN_SCORE, REFUSAL_TEXT, build_prompt, mock_llm
from src.memory import Memory
from src.text import classify_ticket
from src.tools import (
    check_delay_compensation,
    get_order_details,
    predict_refund_risk,
    search_policy,
)

# I match any "ORD..." token (including malformed IDs like ORD00026) and check validity separately.
ORDER_CANDIDATE_RE = re.compile(r"\b(ORD\d*)\b", re.IGNORECASE)
VALID_ORDER_RE = re.compile(r"^ORD\d{6}$", re.IGNORECASE)

# Keywords that tell me a follow-up message refers to the remembered late order.
LATENESS_KEYWORDS = (
    "late",
    "delay",
    "delayed",
    "compensation",
    "compensate",
    "credit",
    "wait",
    "waiting",
    "minutes",
    "eta",
    "arrive",
    "arrived",
    "status",
    "reached",
)

# Patterns that route to key_facts memory ("what is my name?", "which order?").
KEY_FACT_QUERY_PATTERNS = (
    r"\bwhat is my name\b",
    r"\bwho am i\b",
    r"\bwhich order\b",
    r"\bwhat order\b",
    r"\bremind me\b",
    r"\bmy city\b",
    r"\bwhere am i from\b",
)

# Patterns that route to semantic vector_memory recall ("what did I ask earlier?").
RECALL_QUERY_PATTERNS = (
    r"\bwhat did i ask\b",
    r"\basked earlier\b",
    r"\bearlier question\b",
    r"\bpreviously asked\b",
    r"\bbefore about\b",
)

GREETING_PATTERNS = (
    r"^\s*(hi|hello|hey|good morning|good evening|good afternoon)\b",
)


def _is_key_fact_query(text: str) -> bool:
    tl = text.lower()
    return any(re.search(p, tl) for p in KEY_FACT_QUERY_PATTERNS)


def _is_recall_query(text: str) -> bool:
    tl = text.lower()
    return any(re.search(p, tl) for p in RECALL_QUERY_PATTERNS)


def _is_pure_greeting(text: str) -> bool:
    tl = text.lower()
    if any(re.search(p, tl) for p in GREETING_PATTERNS) and not re.search(
        r"\border\b|\brefund\b|\bpolicy\b|\blate\b|\bpromo\b|\bcancel\b|\bapp\b|\bcash\b|\bgold\b|\bmobile\b",
        tl,
    ):
        return True
    return False


def _mentions_lateness_or_comp(text: str) -> bool:
    tl = text.lower()
    return any(re.search(rf"\b{kw}\b", tl) for kw in LATENESS_KEYWORDS)


def _make_trace_entry(
    thought: str,
    action: str,
    action_input: Any,
    observation: Any,
) -> dict[str, Any]:
    # Every trace entry follows the exact Thought -> Action -> Observation schema.
    return {
        "thought": thought,
        "action": action,
        "action_input": action_input,
        "observation": observation,
    }


def run_agent(message: str, session: Memory | None = None) -> dict[str, Any]:
    """Run one turn of Perceive -> Reason -> Act -> Observe and return answer + trace."""
    if session is None:
        session = Memory()

    trace: list[dict[str, Any]] = []

    # 1. VALIDATE empty/whitespace first — refuse politely without touching memory or tools.
    if not isinstance(message, str) or not message.strip():
        msg = "Please enter a message describing your order issue or policy question so I can help."
        trace.append(
            _make_trace_entry(
                thought="Input message is empty or whitespace-only; refusing politely with no tool calls.",
                action="none",
                action_input=None,
                observation="Refused: empty message.",
            )
        )
        return {"answer": msg, "trace": trace, "tools_called": [], "memory_stats": session.buffer_stats()}

    raw_text = message.strip()

    # 2. PERCEIVE — extract order IDs and classify ticket intent using Part C's classifier.
    candidates = [c.upper() for c in ORDER_CANDIDATE_RE.findall(raw_text)]
    order_candidates = [c for c in candidates if len(c) > 3]  # ignore bare word "ORD"
    malformed_ids = [c for c in order_candidates if not VALID_ORDER_RE.match(c)]
    valid_ids = [c for c in order_candidates if VALID_ORDER_RE.match(c)]

    category, confidence = classify_ticket(raw_text)
    perceived = {
        "raw_text": raw_text,
        "order_ids_found": order_candidates,
        "category": category,
        "confidence": round(confidence, 4),
    }

    # 3. VALIDATE malformed order ID (e.g. ORD00026) — refuse politely with ZERO tool calls.
    if malformed_ids:
        bad_id = malformed_ids[0]
        reply = (
            f"Sorry, '{bad_id}' is not a valid order ID. Please provide an order ID in the format "
            "ORD followed by exactly 6 digits (for example, ORD000266)."
        )
        session.add_user_turn(raw_text)
        session.add_ai_turn(reply)
        trace.append(
            _make_trace_entry(
                thought=(
                    f"Perceived={perceived}. Detected malformed order ID '{bad_id}'; "
                    "validating before acting, so refusing politely with zero tool calls."
                ),
                action="none",
                action_input=bad_id,
                observation=f"Refused: malformed order ID '{bad_id}'.",
            )
        )
        return {
            "answer": reply,
            "trace": trace,
            "tools_called": [],
            "perceived": perceived,
            "memory_stats": session.buffer_stats(),
        }

    # I snapshot history and run vector recall BEFORE adding the current turn,
    # so recall() only searches strictly past turns and never returns the question itself.
    history_view = session.history_for_prompt()
    recalled_turns = session.recall(raw_text, k=2) if len(session.vector_memory) > 0 else []

    # Now I save the current turn (updating buffer, key_facts, and vector_memory).
    session.add_user_turn(raw_text)
    remembered_order = session.get_fact("last_order_id", None)

    tools_called: list[str] = []
    context_chunks: list[dict[str, Any]] = []
    memory_source: str | None = None

    # Decision Rule 1: Recall an earlier question from semantic vector memory (tagged [MEMORY]).
    if _is_recall_query(raw_text):
        top_recall = recalled_turns[0] if recalled_turns else None
        if top_recall:
            memory_source = "vector_memory"
            mem_text = (
                f"In turn {top_recall['turn']} (similarity {top_recall['score']:.4f}), "
                f"you asked: \"{top_recall['text']}\"."
            )
            context_chunks.append({"policy_id": "MEMORY", "text": mem_text})
            trace.append(
                _make_trace_entry(
                    thought=(
                        f"Perceived={perceived}. Message asks about a previous question; "
                        f"using vector memory recall (top hit turn {top_recall['turn']}, "
                        f"sim={top_recall['score']:.4f})."
                    ),
                    action="vector_memory_recall",
                    action_input=raw_text,
                    observation=top_recall,
                )
            )
        else:
            context_chunks.append(
                {"policy_id": "MEMORY", "text": "I do not have any earlier questions stored in this session yet."}
            )
            trace.append(
                _make_trace_entry(
                    thought=f"Perceived={perceived}. Recall requested but vector memory is empty.",
                    action="vector_memory_recall",
                    action_input=raw_text,
                    observation=[],
                )
            )

    # Decision Rule 2: Answer remembered name / city / last complained order from key_facts ([MEMORY]).
    elif _is_key_fact_query(raw_text):
        memory_source = "key_facts"
        name = session.get_fact("name", "not provided yet")
        city = session.get_fact("city", "not provided yet")
        last_ord = session.get_fact("last_order_id", "none yet")
        mem_text = (
            f"From our session details, your name is {name}, your city is {city}, "
            f"and the order you complained about is {last_ord}."
        )
        context_chunks.append({"policy_id": "MEMORY", "text": mem_text})
        trace.append(
            _make_trace_entry(
                thought=(
                    f"Perceived={perceived}. Message asks about remembered customer/order facts; "
                    "answering from key_facts memory without calling external tools."
                ),
                action="read_key_facts",
                action_input=["name", "city", "last_order_id"],
                observation=dict(session.key_facts),
            )
        )

    # Decision Rule 3: Friendly greeting (saves introduced name/city into key_facts).
    elif _is_pure_greeting(raw_text) and not valid_ids:
        memory_source = "key_facts"
        name = session.get_fact("name", None)
        city = session.get_fact("city", None)
        if name and city:
            greet = f"Hello {name} from {city}! I have noted your details and can help with order delays, refund risks, or care policies."
        elif name:
            greet = f"Hello {name}! I have noted your name and can help with your Swiggy order or policy questions."
        else:
            greet = "Hello! I am the Swiggy Care Copilot. How can I help with your order or policy question today?"
        context_chunks.append({"policy_id": "MEMORY", "text": greet})
        trace.append(
            _make_trace_entry(
                thought=f"Perceived={perceived}. Pure greeting detected; saved any key facts and greeting customer.",
                action="update_key_facts",
                action_input=raw_text,
                observation=dict(session.key_facts),
            )
        )

    # Decision Rule 4: Order-based path (explicit valid ID, or remembered ID on a lateness/compensation follow-up).
    # Notice I run this regardless of the text classifier's label so order lookups are never skipped.
    elif valid_ids or (remembered_order and _mentions_lateness_or_comp(raw_text)):
        target_order = valid_ids[0] if valid_ids else str(remembered_order)
        source_note = "explicit in message" if valid_ids else "remembered from key_facts"
        if not valid_ids:
            memory_source = "key_facts"

        # Tool 1: always call get_order_details first to confirm the order exists.
        details = get_order_details(target_order)
        tools_called.append("get_order_details")
        trace.append(
            _make_trace_entry(
                thought=(
                    f"Perceived={perceived}. Order ID '{target_order}' ({source_note}); "
                    "calling get_order_details first to verify existence."
                ),
                action="get_order_details",
                action_input=target_order,
                observation=details,
            )
        )

        # If the order does not exist (e.g. ORD999999), I stop immediately — zero further tool calls.
        if "error" in details:
            reply = (
                f"I checked our records and could not find order {target_order}. "
                "Please double-check the order ID and try again."
            )
            session.add_ai_turn(reply)
            return {
                "answer": reply,
                "trace": trace,
                "tools_called": tools_called,
                "perceived": perceived,
                "memory_stats": session.buffer_stats(),
            }

        # Tool 2: apply Policy P01 delay compensation rules.
        comp = check_delay_compensation(target_order)
        tools_called.append("check_delay_compensation")
        trace.append(
            _make_trace_entry(
                thought=(
                    f"Order {target_order} found (delay {details['delay_min']} min); "
                    "applying policy P01 via check_delay_compensation."
                ),
                action="check_delay_compensation",
                action_input=target_order,
                observation=comp,
            )
        )

        # Tool 3: score refund risk with model_v2.pkl so high-risk orders get flagged for human review.
        risk = predict_refund_risk(target_order)
        tools_called.append("predict_refund_risk")
        trace.append(
            _make_trace_entry(
                thought=(
                    f"Order {target_order} verified; running refund-risk model "
                    "via predict_refund_risk to flag high-risk orders for human review."
                ),
                action="predict_refund_risk",
                action_input=target_order,
                observation=risk,
            )
        )

        # I format a single concise Context chunk tagged [P01] so mock_llm quotes the exact figures.
        delay = comp["delay_min"]
        amt = comp["compensation_inr"]
        risk_prob = risk["risk_probability"]
        risk_flag = "high risk" if risk["high_risk"] else "low risk"
        if amt > 0:
            summary = (
                f"Order {target_order} had a promised ETA of {details['promised_eta_min']} min and "
                f"actual delivery of {details['actual_delivery_min']} min (delay {delay} min). "
                f"Under late delivery compensation, you receive INR {amt} wallet credit automatically within 24 hours. "
                f"Refund risk is {risk_prob:.4f} ({risk_flag})."
            )
        else:
            summary = (
                f"Order {target_order} had a promised ETA of {details['promised_eta_min']} min and "
                f"actual delivery of {details['actual_delivery_min']} min (delay {delay} min). "
                f"Since the delay is under 30 minutes, late delivery compensation is INR 0. "
                f"Refund risk is {risk_prob:.4f} ({risk_flag})."
            )
        context_chunks.append({"policy_id": "P01", "text": summary})

    # Decision Rule 5: General policy question (no order ID) -> search_policy (Part D RAG).
    else:
        pol = search_policy(raw_text)
        tools_called.append("search_policy")
        hits = pol.get("results", [])
        trace.append(
            _make_trace_entry(
                thought=(
                    f"Perceived={perceived}. No order ID provided and message is a care/policy query "
                    f"(class='{category}'); retrieving policies via search_policy."
                ),
                action="search_policy",
                action_input=raw_text,
                observation=hits,
            )
        )
        # Apply the same MIN_SCORE hallucination guard from Part D.
        if hits and hits[0]["score"] >= MIN_SCORE:
            context_chunks.extend(hits)
        else:
            context_chunks = []

    # 4. OBSERVE — build prompt with history + key facts + context, then call deterministic mock_llm.
    prompt = build_prompt(
        query=raw_text,
        chunks=context_chunks,
        history=history_view,
        key_facts=session.key_facts,
        recalled_turns=recalled_turns if _is_recall_query(raw_text) else None,
    )
    reply = mock_llm(prompt)
    session.add_ai_turn(reply)

    return {
        "answer": reply,
        "trace": trace,
        "tools_called": tools_called,
        "perceived": perceived,
        "memory_source": memory_source,
        "recalled_turns": recalled_turns,
        "memory_stats": session.buffer_stats(),
    }


def run_part_e() -> None:
    """Run the 12-turn scripted session, 8 scenarios, and invalid-input checks; write docs/agent_report.md."""
    os.makedirs("docs", exist_ok=True)

    # 1. Scripted 12-turn conversation that proves buffer truncation, key_facts, and vector recall.
    scripted_turns = [
        "Hi, I am Aarav from Pune.",
        "My order ORD000266 was very late.",
        "Will I get any compensation for it?",
        "Also what is the refund timeline for UPI?",
        "Can I use two promo codes next time?",
        "How do I change my registered mobile number?",
        "Do Gold members get free delivery?",
        "The app freezes on the cart page.",
        "What is the cancellation fee after the restaurant accepts?",
        "Is Cash on Delivery allowed for a 2500 rupee order?",
        "Remind me which order I complained about and what is my name?",
        "What did I ask earlier about changing my number?",
    ]

    sess = Memory()
    transcript_blocks = []
    for i, user_msg in enumerate(scripted_turns, start=1):
        res = run_agent(user_msg, sess)
        stats = res["memory_stats"]
        recalled_str = "None"
        if res.get("recalled_turns"):
            recalled_str = ", ".join(
                f"Turn {r['turn']} (sim={r['score']:.4f}): \"{r['text']}\""
                for r in res["recalled_turns"]
            )
        tools_str = ", ".join(res["tools_called"]) if res["tools_called"] else "None"
        mem_src = res.get("memory_source") or "None"
        transcript_blocks.append(
            f"### Turn {i}\n"
            f"- **User**: {user_msg}\n"
            f"- **Answer**: {res['answer']}\n"
            f"- **Tools called**: `{tools_str}`\n"
            f"- **Memory component supplying answer**: `{mem_src}`\n"
            f"- **Buffer view**: `{stats['kept_tokens']} / {sess.max_context_tokens}` tokens "
            f"(`{stats['kept_turns']} / {stats['total_turns']}` turns kept; "
            f"older turns dropped: **`{stats['older_turns_dropped']}`**)\n"
            f"- **Recalled turns (vector memory)**: {recalled_str}\n"
        )

    # 2. Eight single-message evaluation scenarios (fresh Memory() session for each one).
    scenarios = [
        (1, "ORD000266 was delivered so late, what do I get?", "delay 104, INR 100, policy P01"),
        (2, "Order ORD000047 arrived late", "delay 58, INR 50, policy P01"),
        (3, "ORD000009 reached after a long wait", "delay 30, INR 50, policy P01"),
        (4, "ORD000001 was a bit late", "delay 29, INR 0"),
        (5, "ORD000002 was fine, just checking the status", "delay 8, INR 0"),
        (6, "ORD999999 never reached me", "only get_order_details called, polite refusal"),
        (7, "Where is ORD00026?", "no tool called, malformed ID rejected"),
        (8, "How long does a card refund take?", "search_policy used, cites P02"),
    ]

    scen_rows = []
    for sid, msg, expected in scenarios:
        res = run_agent(msg, Memory())
        tools_list = res["tools_called"]
        comp_obs = next(
            (t["observation"] for t in res["trace"] if t["action"] == "check_delay_compensation"),
            None,
        )
        if comp_obs and "delay_min" in comp_obs:
            actual_summary = f"delay {comp_obs['delay_min']}, INR {comp_obs['compensation_inr']}, [{comp_obs['policy_id']}]"
        else:
            actual_summary = res["answer"][:80].replace("|", "/")

        if sid == 1:
            match = comp_obs is not None and comp_obs["delay_min"] == 104 and comp_obs["compensation_inr"] == 100 and "[P01]" in res["answer"]
        elif sid == 2:
            match = comp_obs is not None and comp_obs["delay_min"] == 58 and comp_obs["compensation_inr"] == 50 and "[P01]" in res["answer"]
        elif sid == 3:
            match = comp_obs is not None and comp_obs["delay_min"] == 30 and comp_obs["compensation_inr"] == 50 and "[P01]" in res["answer"]
        elif sid == 4:
            match = comp_obs is not None and comp_obs["delay_min"] == 29 and comp_obs["compensation_inr"] == 0
        elif sid == 5:
            match = comp_obs is not None and comp_obs["delay_min"] == 8 and comp_obs["compensation_inr"] == 0
        elif sid == 6:
            match = tools_list == ["get_order_details"] and "could not find" in res["answer"].lower()
        elif sid == 7:
            match = tools_list == [] and "not a valid order id" in res["answer"].lower()
        else:
            match = "search_policy" in tools_list and "[P02]" in res["answer"]

        scen_rows.append(
            {
                "#": sid,
                "message": msg,
                "tools_called": ", ".join(tools_list) if tools_list else "None",
                "actual_result": actual_summary,
                "expected": expected,
                "match": "YES" if match else "NO",
            }
        )

    # 3. Demonstrate the three invalid-input refusal cases explicitly.
    invalid_cases = [
        ("Malformed order ID", "Where is ORD00026?"),
        ("Empty / whitespace message", "   "),
        ("Well-formed unknown order ID", "ORD999999 never reached me"),
    ]
    inv_blocks = []
    for label, msg in invalid_cases:
        res = run_agent(msg, Memory())
        inv_blocks.append(
            f"### {label}\n"
            f"- **Input**: `{msg!r}`\n"
            f"- **Tools called**: `{res['tools_called']}`\n"
            f"- **Answer**: {res['answer']}\n"
            f"- **Trace**: `{res['trace']}`\n"
        )

    scen_header = "| # | Message | Tools Called | Actual Result | Expected | Match |"
    scen_sep = "| --- | --- | --- | --- | --- | --- |"
    scen_lines = [
        f"| {r['#']} | {r['message']} | `{r['tools_called']}` | {r['actual_result']} | {r['expected']} | **{r['match']}** |"
        for r in scen_rows
    ]
    scen_table_md = "\n".join([scen_header, scen_sep, *scen_lines])

    report_md = f"""# Care Agent Report — Tools, Reasoning Loop & Memory

## 1. Explicit Decision Rule Table (`src/agent.py:run_agent`)

Every message runs through **Perceive → Reason → Act → Observe**, recording `thought`, `action`, `action_input`, and `observation` in every trace entry.

| Priority | Condition (after Perception) | Action / Tools Called | Notes |
| --- | --- | --- | --- |
| 1 | Empty or whitespace-only message | None | Polite refusal before updating memory |
| 2 | Malformed order ID (`ORD\\d+` not matching `^ORD\\d{{6}}$`) | None | Polite refusal with format guidance |
| 3 | Recall query ("what did I ask earlier...") | Vector memory `recall(query, k=2)` | Past turn placed first in Context as `[MEMORY]` |
| 4 | Key-fact query ("which order...", "what is my name...") | `session.key_facts.get(...)` | Facts placed first in Context as `[MEMORY]` |
| 5 | Pure greeting / intro | `update_key_facts` only | Greets customer by name/city as `[MEMORY]` |
| 6 | Well-formed order ID in message, OR remembered `last_order_id` when message concerns lateness/compensation | `get_order_details` → (if found) `check_delay_compensation`, `predict_refund_risk` | If `get_order_details` returns `error`, stop immediately with **zero** other tool calls and refuse politely |
| 7 | Policy / general care question (no order ID) | `search_policy(query)` | Top-3 chunks gated by `MIN_SCORE`; returns exact refusal if below threshold |

## 2. Invalid-Input Validation Behaviour

{chr(10).join(inv_blocks)}

## 3. Scripted 12-Turn Session Transcript (`MAX_CONTEXT_TOKENS = 150`)

Key memory checks:
- **Turn 3** contains no order ID and is answered from remembered `key_facts["last_order_id"]` (`ORD000266`), returning delay `104` minutes and `INR 100` (`[P01]`).
- **Turn 11** is answered from `key_facts` (`ORD000266` and `Aarav`) after older turns have been dropped from the 150-token buffer view.
- **Turn 12** is answered via `vector_memory` recall of **Turn 6** (*"How do I change my registered mobile number?"*) with its cosine similarity score shown below.

{chr(10).join(transcript_blocks)}

## 4. Eight Single-Message Scenario Evaluation

{scen_table_md}

## 5. Single Agent vs Multiple Agents

A single agent is the right design here because the Swiggy Care Copilot has a narrow, deterministic workflow with only four fast local tools, a small policy handbook, and shared session state (`Memory`). Keeping perception, validation, tool dispatch, and response generation in one loop avoids inter-agent handoff latency, duplicate prompt tokens, and debugging complexity while making every trace entry easy to audit. I would split this into multiple specialized agents only if tool count, policy complexity, or latency/risk isolation grew substantially—for example, once real external payment gateways, live rider tracking, and escalated human-approval queues are connected. In that split, a **Triage & Guardrail Agent** would validate inputs and classify intent, handing structured `{{"intent", "order_id", "customer_id"}}` to an **Order Resolution Agent** (order DB, P01 compensation, refund-risk model) or a **Policy Specialist Agent** (RAG over large multi-handbook docs), and finally an **Escalation/Response Agent** would merge tool outputs with customer memory into a policy-compliant reply.
"""
    with open(os.path.join("docs", "agent_report.md"), "w", encoding="utf-8") as f:
        f.write(report_md)

    print("Part E complete:")
    for r in scen_rows:
        print(f"  Scenario {r['#']}: match={r['match']} | tools=[{r['tools_called']}] | {r['actual_result']}")


if __name__ == "__main__":
    run_part_e()
