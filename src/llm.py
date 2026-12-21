"""Part D: Prompt builder and deterministic local mock LLM."""
from __future__ import annotations

import os
import re
from typing import Any

from src.rag import load_store, retrieve

REFUSAL_TEXT = "No policy found for this question."
SYSTEM_PROMPT_PATH = os.path.join("prompts", "system_prompt.md")

# Tuned from Part D score separation evidence (updated after running eval if needed).
MIN_SCORE: float = 0.25


def _load_system_prompt() -> str:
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
    tag = str(chunk.get("policy_id") or chunk.get("id") or "SOURCE").strip("[]")
    text = str(chunk.get("text", "")).strip()
    # Strip markdown section heading line for cleaner display inside Context while keeping text intact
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

    if chunks:
        context_lines = [_format_chunk_line(c) for c in chunks]
        context_block = "\n".join(context_lines)
    else:
        context_block = "INSUFFICIENT_CONTEXT"

    history_block = ""
    if history:
        if isinstance(history, str):
            history_block = f"\n\n## History\n{history.strip()}"
        else:
            lines = [f"{turn.get('role', 'user')}: {turn.get('text', '')}" for turn in history]
            history_block = "\n\n## History\n" + "\n".join(lines)

    facts_block = ""
    if key_facts:
        facts_block = "\n\n## Key Facts\n" + ", ".join(f"{k}={v}" for k, v in key_facts.items())

    recall_block = ""
    if recalled_turns:
        rlines = [
            f"Turn {r.get('turn')} (sim={r.get('score', 0.0):.3f}): {r.get('text', '')}"
            for r in recalled_turns
        ]
        recall_block = "\n\n## Recalled Turns\n" + "\n".join(rlines)

    # Ensure all 5 required labelled sections appear explicitly in the returned prompt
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
    m = re.search(r"## Context\s*\n(.*?)(?=\n## |\Z)", prompt, flags=re.DOTALL)
    if not m:
        return REFUSAL_TEXT
    context_body = m.group(1).strip()
    if not context_body or context_body.startswith("INSUFFICIENT_CONTEXT"):
        return REFUSAL_TEXT

    first_line = context_body.splitlines()[0].strip()
    tag_match = re.match(r"^\[([^\]]+)\]\s*(.+)$", first_line)
    if not tag_match:
        return REFUSAL_TEXT

    tag = tag_match.group(1).strip()
    body = tag_match.group(2).strip()

    # Keep strictly under 80 words
    words = body.split()
    if len(words) > 72:
        body = " ".join(words[:72]).rstrip(".,;:") + "."

    return f"{body} [{tag}]"


def answer(
    query: str,
    store: list[dict[str, Any]] | None = None,
    min_score: float | None = None,
) -> str:
    """Retrieve top-3 policy chunks, apply MIN_SCORE gate, build prompt, and call mock_llm."""
    threshold = MIN_SCORE if min_score is None else min_score
    active_store = store if store is not None else load_store()
    hits = retrieve(query, k=3, store=active_store)
    if not hits or hits[0]["score"] < threshold:
        prompt = build_prompt(query, chunks=[], history=None)
        return mock_llm(prompt)

    prompt = build_prompt(query, chunks=hits, history=None)
    return mock_llm(prompt)
