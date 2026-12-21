"""Part D: Prompt builder and deterministic local mock LLM.

How I explain this file:
I keep the whole project 100% free and offline by writing a deterministic mock_llm() instead
of calling a paid API. build_prompt() wraps my retrieved chunks (plus optional memory facts,
history, and recalled turns) with the Goal / Constraint / Format / Example instructions from
prompts/system_prompt.md. mock_llm() parses ONLY the first chunk inside ## Context and cites
its [TAG], or returns the exact refusal sentence when context is insufficient.
"""
from __future__ import annotations

import os
import re
from typing import Any

from src.rag import load_store, retrieve

# Exact refusal string required whenever no policy meets MIN_SCORE.
REFUSAL_TEXT = "No policy found for this question."
SYSTEM_PROMPT_PATH = os.path.join("prompts", "system_prompt.md")

# I chose 0.25 from Part D evidence: out-of-scope topped out at 0.1381 while in-scope started at 0.2763.
MIN_SCORE: float = 0.25


def _load_system_prompt() -> str:
    # I read the static prompt template from prompts/system_prompt.md (with a safe fallback string).
    if os.path.exists(SYSTEM_PROMPT_PATH):
        with open(SYSTEM_PROMPT_PATH, "r", encoding="utf-8") as f:
            return f.read().strip()
    return (
        "## Goal\nAnswer the Swiggy care question using only the provided Context.\n\n"
        "## Constraint\nAnswer only from the context, cite the policy ID, say "
        f"`{REFUSAL_TEXT}` when context does not contain the answer, and keep under 80 words.\n\n"
        "## Format\nShort paragraph ending with [TAG].\n\n"
        "## Example\nUser: Payment failed?\nContext:\n[P05] Auto-reversed in 48 hours.\n"
        "Answer: Failed payments are reversed within 48 hours. [P05]\n"
        f"User: Capital of France?\nContext:\nINSUFFICIENT_CONTEXT\nAnswer: {REFUSAL_TEXT}"
    )


def _format_chunk_line(chunk: dict[str, Any]) -> str:
    # I format each chunk as `[TAG] <single-line text>`, stripping Markdown heading prefixes like `## P05 - ...`.
    tag = str(chunk.get("policy_id") or chunk.get("id") or "SOURCE").strip("[]")
    text = str(chunk.get("text", "")).strip()
    text_single = re.sub(r"^##\s+P\d{2}\s*-\s*[^\n]+\n?", "", text).strip()
    text_single = " ".join(text_single.split())
    return f"[{tag}] {text_single}"


def build_prompt(
    query: str,
    chunks: list[dict[str, Any]] | None = None,
    history: list[dict[str, str]] | str | None = None,
    key_facts: dict[str, Any] | None = None,
    recalled_turns: list[dict[str, Any]] | None = None,
) -> str:
    """Build a structured prompt containing Goal, Context, Constraint, Format, and Example."""
    static_part = _load_system_prompt()

    # If no chunks pass MIN_SCORE, I write INSUFFICIENT_CONTEXT so mock_llm refuses cleanly.
    if chunks:
        context_lines = [_format_chunk_line(c) for c in chunks]
        context_block = "\n".join(context_lines)
    else:
        context_block = "INSUFFICIENT_CONTEXT"

    # In Part E, the agent passes the 150-token buffer view as `history`.
    history_block = ""
    if history:
        if isinstance(history, str):
            history_block = f"\n\n## History\n{history.strip()}"
        else:
            lines = [f"{turn.get('role', 'user')}: {turn.get('text', '')}" for turn in history]
            history_block = "\n\n## History\n" + "\n".join(lines)

    # Key facts (name, city, last_order_id) are included so the prompt always retains core context.
    facts_block = ""
    if key_facts:
        facts_block = "\n\n## Key Facts\n" + ", ".join(f"{k}={v}" for k, v in key_facts.items())

    # Semantically recalled past turns from vector memory are included when answering recall queries.
    recall_block = ""
    if recalled_turns:
        rlines = [
            f"Turn {r.get('turn')} (sim={r.get('score', 0.0):.3f}): {r.get('text', '')}"
            for r in recalled_turns
        ]
        recall_block = "\n\n## Recalled Turns\n" + "\n".join(rlines)

    # I assemble the final prompt string with all required labelled sections.
    prompt = (
        f"{static_part}"
        f"{facts_block}"
        f"{history_block}"
        f"{recall_block}\n\n"
        f"## Context\n{context_block}\n\n"
        f"## Query\n{query}\n"
    )
    return prompt


def mock_llm(prompt: str) -> str:
    """Deterministic local mock LLM that answers strictly from the first Context chunk."""
    # Step 1: Extract the body under `## Context` up to the next `## ` section header.
    m = re.search(r"## Context\s*\n(.*?)(?=\n## |\Z)", prompt, flags=re.DOTALL)
    if not m:
        return REFUSAL_TEXT
    context_body = m.group(1).strip()
    if not context_body or context_body.startswith("INSUFFICIENT_CONTEXT"):
        return REFUSAL_TEXT

    # Step 2: Parse the first context line's `[TAG]` and grounded text body.
    first_line = context_body.splitlines()[0].strip()
    tag_match = re.match(r"^\[([^\]]+)\]\s*(.+)$", first_line)
    if not tag_match:
        return REFUSAL_TEXT

    tag = tag_match.group(1).strip()
    body = tag_match.group(2).strip()

    # Step 3: Enforce the prompt's under-80-words rule by capping long excerpts at 72 words.
    words = body.split()
    if len(words) > 72:
        body = " ".join(words[:72]).rstrip(".,;:") + "."

    # Step 4: Return the grounded statement ending with its exact source tag (e.g. [P05] or [MEMORY]).
    return f"{body} [{tag}]"


def answer(
    query: str,
    store: list[dict[str, Any]] | None = None,
    min_score: float | None = None,
) -> str:
    """Retrieve top-3 policy chunks, apply MIN_SCORE gate, build prompt, and call mock_llm."""
    threshold = MIN_SCORE if min_score is None else min_score
    active_store = store if store is not None else load_store()
    # I retrieve the top 3 sections, refuse anything whose best cosine score falls below MIN_SCORE,
    # and otherwise feed the ranked chunks into build_prompt -> mock_llm.
    hits = retrieve(query, k=3, store=active_store)
    if not hits or hits[0]["score"] < threshold:
        prompt = build_prompt(query, chunks=[], history=None)
        return mock_llm(prompt)

    prompt = build_prompt(query, chunks=hits, history=None)
    return mock_llm(prompt)
