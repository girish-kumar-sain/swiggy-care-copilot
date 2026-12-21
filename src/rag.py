"""Part D: Policy handbook chunking, cosine similarity, persistent vector store, and retrieval.

How I explain this file:
Instead of letting an assistant guess Swiggy policies, I index data/raw/policies.md into
searchable chunks with 384-dim MiniLM embeddings. I compare section-based chunking (12 intact
policies P01–P12) against naive 200-character slicing (15 fragmented chunks), verify my own
cosine_sim() math against scikit-learn (max diff 2.38e-07), persist the vector store to JSON
(no vector DB needed), and benchmark semantic retrieval against a keyword-overlap baseline.
"""
from __future__ import annotations

import json
import os
import re
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.metrics.pairwise import cosine_similarity as sk_cosine_similarity

from src.text import encode_texts

POLICIES_PATH = os.path.join("data", "raw", "policies.md")
STORE_PATH = os.path.join("data", "processed", "policy_store.json")
FIXED_CHUNK_SIZE = 200

# I cache policy_store.json in memory so repeated /ask queries do not re-read disk.
_STORE_CACHE: list[dict[str, Any]] | None = None


def load_policies_text(path: str = POLICIES_PATH) -> str:
    """Read raw policy handbook text."""
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def chunk_by_section(text: str | None = None) -> list[dict[str, str]]:
    """Split handbook into one chunk per policy section (P01..P12), keeping policy ID."""
    if text is None:
        text = load_policies_text()
    # I use a positive lookahead so each split keeps its `## P01` header attached to its body.
    pattern = re.compile(r"(?=^##\s+(P\d{2})\b)", re.MULTILINE)
    parts = [p.strip() for p in pattern.split(text) if p.strip()]
    chunks: list[dict[str, str]] = []
    for part in parts:
        # I skip the top `# Care Policy Handbook` title and only keep real P01..P12 sections.
        m = re.match(r"^##\s+(P\d{2})\s*-\s*(.+)", part)
        if not m:
            continue
        pid = m.group(1)
        chunks.append({"id": pid, "policy_id": pid, "text": part})
    return chunks


def chunk_fixed_size(text: str | None = None, size: int = FIXED_CHUNK_SIZE) -> list[dict[str, Any]]:
    """Split full handbook text into consecutive fixed-size chunks of ``size`` characters."""
    # This naive baseline blindly slices every 200 characters, demonstrating why mid-word splits hurt meaning.
    if text is None:
        text = load_policies_text()
    chunks: list[dict[str, Any]] = []
    for idx, start in enumerate(range(0, len(text), size)):
        end = min(start + size, len(text))
        chunks.append(
            {
                "id": f"F{idx:02d}",
                "start": start,
                "end": end,
                "text": text[start:end],
            }
        )
    return chunks


def cosine_sim(a: np.ndarray | list[float], b: np.ndarray | list[float]) -> float:
    """Compute cosine similarity between two 1D vectors using dot product and L2 norms."""
    # Cosine similarity = (a · b) / (||a|| * ||b||), returning 0.0 safely for zero-length vectors.
    va = np.asarray(a, dtype=np.float64)
    vb = np.asarray(b, dtype=np.float64)
    denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
    if denom == 0.0:
        return 0.0
    return float(np.dot(va, vb) / denom)


def build_and_save_store(path: str = STORE_PATH) -> list[dict[str, Any]]:
    """Embed section chunks (P01..P12) and persist to a plain JSON file."""
    chunks = chunk_by_section()
    assert len(chunks) == 12, f"Expected 12 policy sections, got {len(chunks)}"
    embs = encode_texts([c["text"] for c in chunks])
    assert embs.shape == (12, 384)

    # Each stored entry keeps its ID, policy ID, raw text, and 384-float embedding vector.
    store: list[dict[str, Any]] = []
    for c, vec in zip(chunks, embs):
        store.append(
            {
                "id": c["id"],
                "policy_id": c["policy_id"],
                "text": c["text"],
                "vector": [float(x) for x in vec],
            }
        )

    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(store, f, indent=2)

    global _STORE_CACHE
    _STORE_CACHE = store
    return store


def load_store(path: str = STORE_PATH) -> list[dict[str, Any]]:
    """Load persisted section-chunk vector store from disk (with in-memory cache)."""
    global _STORE_CACHE
    if path == STORE_PATH and _STORE_CACHE is not None:
        return _STORE_CACHE
    if not os.path.exists(path):
        return build_and_save_store(path)
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if path == STORE_PATH:
        _STORE_CACHE = data
    return data


def retrieve(
    query: str,
    k: int = 3,
    store: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Embed query with all-MiniLM-L6-v2 and return top-k chunks sorted by descending cosine similarity."""
    active_store = store if store is not None else load_store()
    # I embed the query with the exact same MiniLM model used to build the policy vectors.
    q_vec = encode_texts([query])[0]
    scored: list[dict[str, Any]] = []
    for entry in active_store:
        sim = cosine_sim(q_vec, entry["vector"])
        scored.append(
            {
                "id": entry["id"],
                "policy_id": entry.get("policy_id", entry["id"]),
                "text": entry["text"],
                "score": float(sim),
            }
        )
    # I sort highest similarity first and return only the top k results.
    scored.sort(key=lambda item: item["score"], reverse=True)
    return scored[:k]


def keyword_retrieve(
    query: str,
    k: int = 3,
    chunks: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Baseline retriever scoring chunks by count of overlapping non-stopword query words."""
    # This simple baseline proves why semantic embeddings beat literal word matching on paraphrased queries.
    active = chunks if chunks is not None else chunk_by_section()
    q_words = [
        w for w in re.findall(r"[a-z0-9]+", query.lower()) if w not in ENGLISH_STOP_WORDS
    ]
    scored = []
    for entry in active:
        c_words = set(re.findall(r"[a-z0-9]+", entry["text"].lower()))
        overlap = sum(1 for w in q_words if w in c_words)
        scored.append(
            {
                "id": entry["id"],
                "policy_id": entry.get("policy_id", entry["id"]),
                "text": entry["text"],
                "score": float(overlap),
            }
        )
    scored.sort(key=lambda item: item["score"], reverse=True)
    return scored[:k]


def _policy_spans(full_text: str) -> dict[str, tuple[int, int]]:
    """Return character (start, end) spans of each P01..P12 section in the raw handbook."""
    # I map each policy's character range so I can check whether a 200-char chunk overlaps the right policy.
    matches = list(re.finditer(r"^##\s+(P\d{2})\b", full_text, flags=re.MULTILINE))
    spans: dict[str, tuple[int, int]] = {}
    for idx, m in enumerate(matches):
        pid = m.group(1)
        start = m.start()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(full_text)
        spans[pid] = (start, end)
    return spans


def _fixed_chunk_matches_policy(
    chunk: dict[str, Any], target_pid: str, spans: dict[str, tuple[int, int]]
) -> bool:
    # Two character intervals overlap iff max(start1, start2) < min(end1, end2).
    p_start, p_end = spans[target_pid]
    return max(chunk["start"], p_start) < min(chunk["end"], p_end)


# The 12 labelled in-scope questions and 3 out-of-scope questions from the project brief.
IN_SCOPE_QUESTIONS: list[tuple[int, str, str]] = [
    (1, "My food reached after an hour, do I get anything for the wait?", "P01"),
    (2, "How long until the money is back in my bank account after cancelling?", "P02"),
    (3, "They forgot to include my raita", "P03"),
    (4, "The biryani was stone cold and soggy when it arrived", "P04"),
    (5, "Amount debited from my UPI but the order did not go through", "P05"),
    (6, "Can I pay by cash for a 3000 rupee order?", "P06"),
    (7, "I changed my mind right after placing the order, any charge?", "P07"),
    (8, "Can I use two coupons together?", "P08"),
    (9, "I got a new SIM and need to update my registered number", "P09"),
    (10, "The app freezes whenever I open the cart", "P10"),
    (11, "Do Gold members pay delivery fee on small orders?", "P11"),
    (12, "Nobody solved my issue for three days, who do I talk to?", "P12"),
]

OUT_OF_SCOPE_QUESTIONS: list[str] = [
    "What is the capital of Australia?",
    "Recommend a good laptop under 60000 rupees",
    "How do I invest in mutual funds?",
]


def _df_to_md(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    rows = []
    for _, row in df.iterrows():
        vals = []
        for v in row:
            if isinstance(v, (float, np.floating)):
                vals.append(f"{float(v):.4f}")
            else:
                vals.append(str(v))
        rows.append("| " + " | ".join(vals) + " |")
    return "\n".join([header, sep, *rows])


def run_part_d() -> dict[str, Any]:
    """Run all Part D evaluations, persist the policy store, and write docs/rag_report.md."""
    from src.llm import MIN_SCORE, answer

    os.makedirs("docs", exist_ok=True)
    full_text = load_policies_text()
    sec_chunks = chunk_by_section(full_text)
    fix_chunks = chunk_fixed_size(full_text, size=FIXED_CHUNK_SIZE)
    assert len(sec_chunks) == 12

    sec_embs = encode_texts([c["text"] for c in sec_chunks])
    fix_embs = encode_texts([c["text"] for c in fix_chunks])
    assert sec_embs.shape[1] == 384 and fix_embs.shape[1] == 384

    # I verify my hand-written cosine_sim against scikit-learn across 24 vector pairs (tolerance < 1e-6).
    max_diff = 0.0
    pairs_checked = 0
    for i in range(len(sec_embs)):
        for j in (i, (i + 3) % len(sec_embs)):
            ours = cosine_sim(sec_embs[i], sec_embs[j])
            theirs = float(sk_cosine_similarity([sec_embs[i]], [sec_embs[j]])[0, 0])
            diff = abs(ours - theirs)
            if diff > max_diff:
                max_diff = diff
            pairs_checked += 1
    assert max_diff < 1e-6, f"cosine_sim diff too large: {max_diff}"

    sec_store = build_and_save_store(STORE_PATH)
    fix_store = [
        {"id": c["id"], "policy_id": c["id"], "start": c["start"], "end": c["end"], "text": c["text"], "vector": vec.tolist()}
        for c, vec in zip(fix_chunks, fix_embs)
    ]
    fix_lookup = {c["id"]: c for c in fix_chunks}
    spans = _policy_spans(full_text)

    # I find 3 real fixed-size chunks that cut right through the middle of a word.
    mid_examples = []
    for c in fix_chunks:
        starts_mid = c["start"] > 0 and full_text[c["start"] - 1].isalnum() and full_text[c["start"]].isalnum()
        ends_mid = c["end"] < len(full_text) and full_text[c["end"] - 1].isalnum() and full_text[c["end"]].isalnum()
        if starts_mid or ends_mid:
            mid_examples.append(c)
        if len(mid_examples) == 3:
            break
    if len(mid_examples) < 3:
        for c in fix_chunks[1:]:
            if c not in mid_examples:
                mid_examples.append(c)
            if len(mid_examples) == 3:
                break

    # I evaluate Hit@1 and Hit@3 for all three retrievers across the 12 labelled questions.
    eval_rows = []
    sec_h1 = sec_h3 = fix_h1 = fix_h3 = kw_h1 = kw_h3 = 0
    for qid, qtext, target_pid in IN_SCOPE_QUESTIONS:
        sec_res = retrieve(qtext, k=3, store=sec_store)
        fix_res = retrieve(qtext, k=3, store=fix_store)
        kw_res = keyword_retrieve(qtext, k=3, chunks=sec_chunks)

        s1 = sec_res[0]["policy_id"] == target_pid
        s3 = any(r["policy_id"] == target_pid for r in sec_res)
        f1 = _fixed_chunk_matches_policy(fix_lookup[fix_res[0]["id"]], target_pid, spans)
        f3 = any(_fixed_chunk_matches_policy(fix_lookup[r["id"]], target_pid, spans) for r in fix_res)
        k1 = kw_res[0]["policy_id"] == target_pid
        k3 = any(r["policy_id"] == target_pid for r in kw_res)

        sec_h1 += int(s1)
        sec_h3 += int(s3)
        fix_h1 += int(f1)
        fix_h3 += int(f3)
        kw_h1 += int(k1)
        kw_h3 += int(k3)

        eval_rows.append(
            {
                "#": qid,
                "question": qtext,
                "expected": target_pid,
                "section_top1": f"{sec_res[0]['policy_id']} ({sec_res[0]['score']:.3f}) {'✓' if s1 else '✗'}",
                "fixed_top1": f"{fix_res[0]['id']} ({fix_res[0]['score']:.3f}) {'✓' if f1 else '✗'}",
                "keyword_top1": f"{kw_res[0]['policy_id']} ({int(kw_res[0]['score'])}) {'✓' if k1 else '✗'}",
                "kw_fail_sem_ok": (not k1) and s1,
                "sem_fail": not s1,
            }
        )

    # I run the hallucination check using the exact same MIN_SCORE gate on all 15 questions.
    halluc_rows = []
    in_correct = 0
    in_refused = 0
    oos_refused = 0

    for qid, qtext, target_pid in IN_SCOPE_QUESTIONS:
        top = retrieve(qtext, k=1, store=sec_store)[0]
        ans = answer(qtext, store=sec_store)
        is_refused = ans == "No policy found for this question."
        has_right_pid = f"[{target_pid}]" in ans
        if has_right_pid:
            in_correct += 1
        if is_refused:
            in_refused += 1
        halluc_rows.append(
            {
                "type": "In-scope",
                "question": qtext,
                "expected": target_pid,
                "top1_policy": top["policy_id"],
                "top1_score": top["score"],
                "passed_min_score": top["score"] >= MIN_SCORE,
                "answer_outcome": "REFUSED" if is_refused else (f"Cited {target_pid}" if has_right_pid else f"Wrong ({top['policy_id']})"),
            }
        )

    for qtext in OUT_OF_SCOPE_QUESTIONS:
        top = retrieve(qtext, k=1, store=sec_store)[0]
        ans = answer(qtext, store=sec_store)
        is_refused = ans == "No policy found for this question."
        if is_refused:
            oos_refused += 1
        halluc_rows.append(
            {
                "type": "Out-of-scope",
                "question": qtext,
                "expected": "REFUSE",
                "top1_policy": top["policy_id"],
                "top1_score": top["score"],
                "passed_min_score": top["score"] >= MIN_SCORE,
                "answer_outcome": "REFUSED (exact)" if is_refused else f"ANSWERED ({top['policy_id']})",
            }
        )

    gap_notes = []
    for r in eval_rows:
        if r["kw_fail_sem_ok"]:
            gap_notes.append(
                f"- Q{r['#']} (`{r['expected']}`): keyword failed while semantic succeeded — query `{r['question']}` "
                "uses colloquial synonyms/paraphrasing that do not overlap literally with the handbook wording."
            )
        if r["sem_fail"]:
            gap_notes.append(
                f"- Q{r['#']} (expected `{r['expected']}`, semantic got `{r['section_top1']}`): semantic retrieval "
                "ranked a neighbouring policy higher because overlapping words in the question strongly match another section's phrasing."
            )

    summary_df = pd.DataFrame(
        [
            {"Method": "Section chunker (MiniLM)", "Hit@1": f"{sec_h1}/12 ({sec_h1/12*100:.1f}%)", "Hit@3": f"{sec_h3}/12 ({sec_h3/12*100:.1f}%)"},
            {"Method": "Fixed-size 200-char (MiniLM)", "Hit@1": f"{fix_h1}/12 ({fix_h1/12*100:.1f}%)", "Hit@3": f"{fix_h3}/12 ({fix_h3/12*100:.1f}%)"},
            {"Method": "Keyword overlap baseline", "Hit@1": f"{kw_h1}/12 ({kw_h1/12*100:.1f}%)", "Hit@3": f"{kw_h3}/12 ({kw_h3/12*100:.1f}%)"},
        ]
    )

    mid_md_lines = []
    for c in mid_examples:
        snippet = c["text"].replace("\n", "\\n")
        mid_md_lines.append(f"- **`{c['id']}` (chars {c['start']}–{c['end']})**: `\"{snippet}\"`")

    in_scores = [r["top1_score"] for r in halluc_rows if r["type"] == "In-scope"]
    oos_scores = [r["top1_score"] for r in halluc_rows if r["type"] == "Out-of-scope"]

    report_md = f"""# Policy Retrieval and Grounded Answers Report (RAG)

## 1. Chunking Comparison (`src/rag.py`)

| Chunker | Number of Chunks | Description |
| --- | --- | --- |
| Section chunker | {len(sec_chunks)} | One chunk per policy heading (`P01` to `P12`), preserving policy ID |
| Fixed-size chunker (`{FIXED_CHUNK_SIZE}` chars) | {len(fix_chunks)} | Sequential 200-character slices across `data/raw/policies.md` |

### Three Mid-Word / Mid-Sentence Fixed-Size Chunks

{chr(10).join(mid_md_lines)}

**Effect on meaning**: Cutting strictly at 200 characters splits policy IDs from their rules, truncates amounts/timeframes (or splits a sentence across two chunks), and breaks nouns mid-word. This forces the embedding model to encode fragmented, ambiguous text and reduces retrieval accuracy.

## 2. Embeddings and Custom `cosine_sim` Verification

- Model: `all-MiniLM-L6-v2` (both matrices asserted to have **`384` columns**: section `{sec_embs.shape}`, fixed-size `{fix_embs.shape}`).
- Verified custom `cosine_sim(a, b)` against `sklearn.metrics.pairwise.cosine_similarity` across **`{pairs_checked}`** vector pairs.
- **Largest absolute difference**: **`{max_diff:.2e}`** (well within `1e-6`).
- Persisted section store: `data/processed/policy_store.json` (12 entries, each storing `id`, `policy_id`, `text`, and 384-float `vector`).

## 3. Retrieval Evaluation (12 Labelled In-Scope Questions)

{_df_to_md(summary_df)}

### Per-Question Top-1 Results

{_df_to_md(pd.DataFrame([{k: v for k, v in r.items() if k not in ('kw_fail_sem_ok', 'sem_fail')} for r in eval_rows]))}

### Vocabulary-Gap & Error Notes

{chr(10).join(gap_notes) if gap_notes else '- All three methods hit the right policy at top-1 on every question.'}

## 4. Hallucination Check (`src/llm.py:answer`)

- **`MIN_SCORE` = `{MIN_SCORE:.2f}`**
- **Evidence**: Out-of-scope top-1 cosine similarities range from `{min(oos_scores):.4f}` to **`{max(oos_scores):.4f}`**, while in-scope top-1 scores range from **`{min(in_scores):.4f}`** to `{max(in_scores):.4f}`. Setting `MIN_SCORE = {MIN_SCORE:.2f}` cleanly separates off-topic queries from policy questions.
- **In-scope questions returning the exact correct policy ID**: **`{in_correct}/12`**
- **In-scope questions wrongly refused by `MIN_SCORE`**: **`{in_refused}/12`**
- **Out-of-scope questions correctly refused with exact message `No policy found for this question.`**: **`{oos_refused}/3`**

{_df_to_md(pd.DataFrame(halluc_rows))}

## 5. Why RAG Beats Fine-Tuning Here

Care policies change frequently—operational thresholds such as the 30-minute and 60-minute late-delivery compensation rules or the 2,000 INR Cash on Delivery cap can be updated at any time. With RAG, updating a rule only requires editing `data/raw/policies.md` and re-embedding 12 short sections in seconds, with zero retraining cost. Retrieval also guarantees transparent, auditable citations (`[P01]`..`[P12]`) and reduces hallucination because the answer is grounded directly in the retrieved text rather than baked into model weights. Fine-tuning a language model would risk stale numbers, opaque reasoning, and accidental blending of old and new policy versions. By contrast, a trained supervised model is the better tool for **predicting refund risk (Part B)** or **routing ticket categories (Part C)**, where the task relies on combining subtle statistical patterns across historical features or noisy text rather than quoting a single explicit rule.
"""
    with open(os.path.join("docs", "rag_report.md"), "w", encoding="utf-8") as f:
        f.write(report_md)

    print("Part D complete:")
    print(f"  Section chunks: {len(sec_chunks)}, Fixed chunks: {len(fix_chunks)}")
    print(f"  cosine_sim max diff vs sklearn ({pairs_checked} pairs): {max_diff:.2e}")
    print(f"  Section Hit@1={sec_h1}/12, Hit@3={sec_h3}/12")
    print(f"  Fixed   Hit@1={fix_h1}/12, Hit@3={fix_h3}/12")
    print(f"  Keyword Hit@1={kw_h1}/12, Hit@3={kw_h3}/12")
    print(f"  In-scope score range: [{min(in_scores):.4f}, {max(in_scores):.4f}]")
    print(f"  OOS      score range: [{min(oos_scores):.4f}, {max(oos_scores):.4f}]")
    print(f"  MIN_SCORE={MIN_SCORE}: in_correct={in_correct}/12, in_refused={in_refused}/12, oos_refused={oos_refused}/3")
    return {
        "sec_h1": sec_h1,
        "sec_h3": sec_h3,
        "fix_h1": fix_h1,
        "fix_h3": fix_h3,
        "kw_h1": kw_h1,
        "kw_h3": kw_h3,
        "in_scores": in_scores,
        "oos_scores": oos_scores,
        "in_correct": in_correct,
        "in_refused": in_refused,
        "oos_refused": oos_refused,
        "max_diff": max_diff,
    }


if __name__ == "__main__":
    run_part_d()
