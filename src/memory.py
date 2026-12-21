"""Part E: Conversation Memory with buffer, key facts, vector recall, and context-window guard."""
from __future__ import annotations

import re
from typing import Any

import numpy as np

from src.rag import cosine_sim
from src.text import encode_texts

MAX_CONTEXT_TOKENS = 150

_NAME_RE = re.compile(
    r"\b(?:i am|my name is)\s+([A-Za-z][A-Za-z'-]*)",
    re.IGNORECASE,
)
_CITY_RE = re.compile(
    r"\bfrom\s+([A-Za-z][A-Za-z ]*?)(?=[.,!?]|$|\s+(?:and|my|order|i\b|please|the|was))",
    re.IGNORECASE,
)
_VALID_ORDER_RE = re.compile(r"\b(ORD\d{6})\b", re.IGNORECASE)


def count_tokens(text: str) -> int:
    """Approximate token count as the number of whitespace-separated words."""
    return len(str(text).split())


class Memory:
    """Three-part session memory: buffer, key facts, and semantic vector memory."""

    def __init__(self, max_context_tokens: int = MAX_CONTEXT_TOKENS):
        self.max_context_tokens = max_context_tokens
        self.buffer: list[dict[str, str]] = []
        self.key_facts: dict[str, Any] = {}
        self.vector_memory: list[dict[str, Any]] = []
        self._user_turn_count: int = 0

    def update_key_facts(self, user_text: str) -> None:
        """Extract name, city, and last valid order ID from a user message."""
        name_m = _NAME_RE.search(user_text)
        if name_m:
            self.key_facts["name"] = name_m.group(1).strip().title()

        city_m = _CITY_RE.search(user_text)
        if city_m:
            candidate = city_m.group(1).strip()
            # Filter out non-city filler words like "a", "my", "the"
            if candidate and candidate.lower() not in {"a", "an", "the", "my", "your", "here", "there"}:
                self.key_facts["city"] = candidate.title()

        order_m = _VALID_ORDER_RE.findall(user_text)
        if order_m:
            self.key_facts["last_order_id"] = order_m[-1].upper()

    def add_user_turn(self, text: str) -> int:
        """Append a user turn to buffer, update key facts, and embed into vector memory."""
        self._user_turn_count += 1
        turn_num = self._user_turn_count
        self.buffer.append({"role": "user", "text": text})
        self.update_key_facts(text)
        vec = encode_texts([text])[0]
        self.vector_memory.append(
            {
                "turn": turn_num,
                "text": text,
                "vector": np.asarray(vec, dtype=np.float32),
            }
        )
        return turn_num

    def add_ai_turn(self, text: str) -> None:
        """Append an AI reply to the conversation buffer."""
        self.buffer.append({"role": "AI", "text": text})

    def get_fact(self, key: str, default: Any = None) -> Any:
        """Safe key-facts getter using dict.get() so missing facts never raise."""
        return self.key_facts.get(key, default)

    def recall(self, query: str, k: int = 2, exclude_last_n: int = 0) -> list[dict[str, Any]]:
        """Return the k most similar past user turns by cosine similarity."""
        candidates = (
            self.vector_memory[:-exclude_last_n]
            if exclude_last_n > 0
            else list(self.vector_memory)
        )
        if not candidates:
            return []
        q_vec = encode_texts([query])[0]
        scored = []
        for entry in candidates:
            sim = cosine_sim(q_vec, entry["vector"])
            scored.append(
                {
                    "turn": int(entry["turn"]),
                    "text": entry["text"],
                    "score": float(sim),
                }
            )
        scored.sort(key=lambda x: x["score"], reverse=True)
        return scored[:k]

    def history_for_prompt(self) -> list[dict[str, str]]:
        """Return the most recent buffer turns that fit within MAX_CONTEXT_TOKENS words."""
        selected: list[dict[str, str]] = []
        used_tokens = 0
        for turn in reversed(self.buffer):
            t_len = count_tokens(turn["text"])
            if used_tokens + t_len > self.max_context_tokens:
                break
            selected.append(turn)
            used_tokens += t_len
        selected.reverse()
        return selected

    def buffer_stats(self) -> dict[str, Any]:
        """Return token usage and truncation metadata for the buffer view."""
        kept = self.history_for_prompt()
        kept_tokens = sum(count_tokens(t["text"]) for t in kept)
        total_tokens = sum(count_tokens(t["text"]) for t in self.buffer)
        return {
            "total_turns": len(self.buffer),
            "kept_turns": len(kept),
            "total_tokens": total_tokens,
            "kept_tokens": kept_tokens,
            "older_turns_dropped": len(kept) < len(self.buffer),
        }
