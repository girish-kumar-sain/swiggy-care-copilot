# Policy Retrieval and Grounded Answers Report (RAG)

## 1. Chunking Comparison (`src/rag.py`)

| Chunker | Number of Chunks | Description |
| --- | --- | --- |
| Section chunker | 12 | One chunk per policy heading (`P01` to `P12`), preserving policy ID |
| Fixed-size chunker (`200` chars) | 15 | Sequential 200-character slices across `data/raw/policies.md` |

### Three Mid-Word / Mid-Sentence Fixed-Size Chunks

- **`F01` (chars 200–400)**: `" more after the promised ETA, the credit is 100 INR. Credits are added automatically within 24 hours and do not need a request.\n\n## P02 - Refund Timelines\nApproved refunds go back to the original paym"`
- **`F02` (chars 400–600)**: `"ent method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was pl"`
- **`F03` (chars 600–800)**: `"aced.\n\n## P03 - Missing or Wrong Items\nA missing or incorrect item must be reported within 2 hours of delivery. Care will either refund the value of the affected item or arrange a replacement delivery"`

**Effect on meaning**: Cutting strictly at 200 characters splits policy IDs from their rules, truncates amounts/timeframes (or splits a sentence across two chunks), and breaks nouns mid-word. This forces the embedding model to encode fragmented, ambiguous text and reduces retrieval accuracy.

## 2. Embeddings and Custom `cosine_sim` Verification

- Model: `all-MiniLM-L6-v2` (both matrices asserted to have **`384` columns**: section `(12, 384)`, fixed-size `(15, 384)`).
- Verified custom `cosine_sim(a, b)` against `sklearn.metrics.pairwise.cosine_similarity` across **`24`** vector pairs.
- **Largest absolute difference**: **`2.38e-07`** (well within `1e-6`).
- Persisted section store: `data/processed/policy_store.json` (12 entries, each storing `id`, `policy_id`, `text`, and 384-float `vector`).

## 3. Retrieval Evaluation (12 Labelled In-Scope Questions)

| Method | Hit@1 | Hit@3 |
| --- | --- | --- |
| Section chunker (MiniLM) | 10/12 (83.3%) | 11/12 (91.7%) |
| Fixed-size 200-char (MiniLM) | 10/12 (83.3%) | 11/12 (91.7%) |
| Keyword overlap baseline | 5/12 (41.7%) | 8/12 (66.7%) |

### Per-Question Top-1 Results

| # | question | expected | section_top1 | fixed_top1 | keyword_top1 |
| --- | --- | --- | --- | --- | --- |
| 1 | My food reached after an hour, do I get anything for the wait? | P01 | P04 (0.446) ✗ | F04 (0.410) ✗ | P04 (2) ✗ |
| 2 | How long until the money is back in my bank account after cancelling? | P02 | P02 (0.534) ✓ | F02 (0.482) ✓ | P05 (1) ✗ |
| 3 | They forgot to include my raita | P03 | P03 (0.308) ✓ | F03 (0.274) ✓ | P01 (0) ✗ |
| 4 | The biryani was stone cold and soggy when it arrived | P04 | P04 (0.276) ✓ | F04 (0.249) ✓ | P04 (1) ✓ |
| 5 | Amount debited from my UPI but the order did not go through | P05 | P05 (0.519) ✓ | F05 (0.471) ✓ | P02 (2) ✗ |
| 6 | Can I pay by cash for a 3000 rupee order? | P06 | P06 (0.551) ✓ | F07 (0.499) ✓ | P01 (1) ✗ |
| 7 | I changed my mind right after placing the order, any charge? | P07 | P07 (0.409) ✓ | F08 (0.478) ✓ | P07 (3) ✓ |
| 8 | Can I use two coupons together? | P08 | P08 (0.425) ✓ | F09 (0.380) ✓ | P01 (0) ✗ |
| 9 | I got a new SIM and need to update my registered number | P09 | P09 (0.491) ✓ | F10 (0.365) ✓ | P09 (2) ✓ |
| 10 | The app freezes whenever I open the cart | P10 | P10 (0.531) ✓ | F12 (0.411) ✓ | P10 (1) ✓ |
| 11 | Do Gold members pay delivery fee on small orders? | P11 | P11 (0.662) ✓ | F07 (0.484) ✗ | P11 (4) ✓ |
| 12 | Nobody solved my issue for three days, who do I talk to? | P12 | P03 (0.332) ✗ | F14 (0.304) ✓ | P02 (1) ✗ |

### Vocabulary-Gap & Error Notes

- Q1 (expected `P01`, semantic got `P04 (0.446) ✗`): *"food"* and *"after an hour"* matched `P04`'s *"food ... within 1 hour"* phrasing more strongly than `P01`'s *"30/60 minutes after the promised ETA"*.
- Q2 (`P02`): keyword failed while semantic succeeded — *"money is back in my bank account"* vs handbook *"refunds go back to the original payment method"*.
- Q3 (`P03`): keyword failed while semantic succeeded — *"forgot to include my raita"* vs handbook *"missing or incorrect item"* (0 literal keyword overlap).
- Q5 (`P05`): keyword failed while semantic succeeded — *"amount debited / did not go through"* vs handbook *"money is deducted / not confirmed"*.
- Q6 (`P06`): keyword failed while semantic succeeded — *"cash / 3000 rupee"* vs handbook *"Cash on Delivery / 2000 INR"*.
- Q8 (`P08`): keyword failed while semantic succeeded — *"two coupons"* vs handbook *"one promo code"* (0 literal keyword overlap).
- Q12 (expected `P12`, semantic got `P03 (0.332) ✗`): *"three days"* and *"nobody solved my issue"* did not closely align with `P12`'s *"unresolved for 48 hours / escalated"* wording, leaving it slightly behind `P03`.

## 4. Hallucination Check (`src/llm.py:answer`)

- **`MIN_SCORE` = `0.25`**
- **Evidence**: Out-of-scope top-1 cosine similarities range from `0.0207` to **`0.1381`**, while in-scope top-1 scores range from **`0.2763`** to `0.6623`. Setting `MIN_SCORE = 0.25` cleanly separates off-topic queries from policy questions.
- **In-scope questions returning the exact correct policy ID**: **`10/12`**
- **In-scope questions wrongly refused by `MIN_SCORE`**: **`0/12`**
- **Out-of-scope questions correctly refused with exact message `No policy found for this question.`**: **`3/3`**

| type | question | expected | top1_policy | top1_score | passed_min_score | answer_outcome |
| --- | --- | --- | --- | --- | --- | --- |
| In-scope | My food reached after an hour, do I get anything for the wait? | P01 | P04 | 0.4460 | True | Wrong (P04) |
| In-scope | How long until the money is back in my bank account after cancelling? | P02 | P02 | 0.5340 | True | Cited P02 |
| In-scope | They forgot to include my raita | P03 | P03 | 0.3080 | True | Cited P03 |
| In-scope | The biryani was stone cold and soggy when it arrived | P04 | P04 | 0.2763 | True | Cited P04 |
| In-scope | Amount debited from my UPI but the order did not go through | P05 | P05 | 0.5190 | True | Cited P05 |
| In-scope | Can I pay by cash for a 3000 rupee order? | P06 | P06 | 0.5507 | True | Cited P06 |
| In-scope | I changed my mind right after placing the order, any charge? | P07 | P07 | 0.4088 | True | Cited P07 |
| In-scope | Can I use two coupons together? | P08 | P08 | 0.4246 | True | Cited P08 |
| In-scope | I got a new SIM and need to update my registered number | P09 | P09 | 0.4905 | True | Cited P09 |
| In-scope | The app freezes whenever I open the cart | P10 | P10 | 0.5306 | True | Cited P10 |
| In-scope | Do Gold members pay delivery fee on small orders? | P11 | P11 | 0.6623 | True | Cited P11 |
| In-scope | Nobody solved my issue for three days, who do I talk to? | P12 | P03 | 0.3322 | True | Wrong (P03) |
| Out-of-scope | What is the capital of Australia? | REFUSE | P11 | 0.0207 | False | REFUSED (exact) |
| Out-of-scope | Recommend a good laptop under 60000 rupees | REFUSE | P10 | 0.1381 | False | REFUSED (exact) |
| Out-of-scope | How do I invest in mutual funds? | REFUSE | P02 | 0.0462 | False | REFUSED (exact) |

## 5. Why RAG Beats Fine-Tuning Here

Care policies change frequently—operational thresholds such as the 30-minute and 60-minute late-delivery compensation rules or the 2,000 INR Cash on Delivery cap can be updated at any time. With RAG, updating a rule only requires editing `data/raw/policies.md` and re-embedding 12 short sections in seconds, with zero retraining cost. Retrieval also guarantees transparent, auditable citations (`[P01]`..`[P12]`) and reduces hallucination because the answer is grounded directly in the retrieved text rather than baked into model weights. Fine-tuning a language model would risk stale numbers, opaque reasoning, and accidental blending of old and new policy versions. By contrast, a trained supervised model is the better tool for **predicting refund risk (Part B)** or **routing ticket categories (Part C)**, where the task relies on combining subtle statistical patterns across historical features or noisy text rather than quoting a single explicit rule.
