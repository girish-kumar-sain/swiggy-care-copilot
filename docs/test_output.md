# End-to-End Test Output Log

Verbatim output produced by running the full acceptance verification across Parts A–F on **2026-12-23 18:57:44** (with `HF_HUB_OFFLINE=1` using the locally cached `all-MiniLM-L6-v2` model).

```text
Swiggy Care Copilot — End-to-End Acceptance Verification
Run timestamp: 2026-12-23 18:57:44
Python: 3.13.7
================================================================
[PASS] Layout check: 37/37 required paths present; data/raw=['orders.csv', 'policies.md', 'tickets.csv']
[PASS] Part A: raw=(4080, 21), dupes=80, clean=(4000, 22), nulls=0, features=(4000, 37)
[PASS] Part B/F: model_v1 & model_v2 loaded, RISK_THRESHOLD=0.2, 20-order max_diff_mem=0.00e+00, max_diff_csv=0.00e+00
[PASS] Part C: clean_text verified on 900 tickets; probe -> ('late_delivery', 0.9916)
[PASS] Part D: 12 section chunks, cosine_sim max_diff=5.69e-08, MIN_SCORE=0.25, 3/3 OOS exact refusal
[PASS] Part E: 5/5 P01 boundary checks, 3/3 invalid-input guards, and card refund [P02] verified
[PASS] Part F: FastAPI routes verified -> {'/health': ['GET'], '/predict-risk': ['POST'], '/triage': ['POST'], '/ask': ['POST']}
[PASS] Git check: branch=main, commits_before_this_log=22, Parts A-F all named
================================================================
RESULT: ALL END-TO-END CHECKS PASSED.
```
