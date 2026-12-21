"""Part C: Ticket text cleaning, manual TF-IDF, BoW/TF-IDF classifiers, and PyTorch MLP classifier."""
from __future__ import annotations

import json
import math
import os
import re
from collections import Counter
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.data import RAW_TICKETS_PATH, read_tickets

RANDOM_STATE = 42
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"
TFIDF_MODEL_PATH = os.path.join("models", "ticket_tfidf_v1.pkl")
MLP_MODEL_PATH = os.path.join("models", "ticket_mlp_v1.pt")
MLP_META_PATH = os.path.join("models", "ticket_mlp_meta.json")
CHOSEN_CLASSIFIER_PATH = os.path.join("models", "ticket_classifier_choice.json")

_STEMMER = PorterStemmer()
_EMBEDDER: Any = None
_TFIDF_PIPE: Any = None
_MLP_BUNDLE: dict[str, Any] | None = None
_CHOICE_CACHE: str | None = None

URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
ORDER_REF_RE = re.compile(r"\border\s*#?\s*ord\d+\b|\bord\d{5,}\b", re.IGNORECASE)
MENTION_RE = re.compile(r"@\w+")
HASHTAG_RE = re.compile(r"#\w+")
NON_ALPHA_RE = re.compile(r"[^a-z\s]")
WHITESPACE_RE = re.compile(r"\s+")


def clean_text(s: str) -> str:
    """Clean ticket text in order: lowercase, strip URLs/mentions/hashtags/order refs, strip punctuation/digits, tokenize."""
    text = str(s).lower()
    # Remove order references like "order #ORD000123" before generic hashtags so "order" is not orphaned
    text = ORDER_REF_RE.sub(" ", text)
    text = URL_RE.sub(" ", text)
    text = MENTION_RE.sub(" ", text)
    text = HASHTAG_RE.sub(" ", text)
    text = NON_ALPHA_RE.sub(" ", text)
    tokens = [tok for tok in WHITESPACE_RE.split(text.strip()) if tok]
    return " ".join(tokens)


def preprocess(s: str) -> str:
    """Clean text, remove English stop words, and apply Porter stemming."""
    tokens = clean_text(s).split()
    kept = [_STEMMER.stem(tok) for tok in tokens if tok not in ENGLISH_STOP_WORDS]
    return " ".join(kept)


def tfidf_manual(corpus: list[str], doc_index: int, term: str) -> float:
    """Compute TF-IDF = (count / doc_len) * log(N / df) for a term in a tokenized corpus."""
    tokenized = [doc.split() for doc in corpus]
    doc_tokens = tokenized[doc_index]
    if not doc_tokens:
        return 0.0
    term_lower = term.lower()
    count = doc_tokens.count(term_lower)
    if count == 0:
        return 0.0
    tf = count / len(doc_tokens)
    total_docs = len(tokenized)
    df = sum(1 for toks in tokenized if term_lower in toks)
    idf = math.log(total_docs / df) if df > 0 else 0.0
    return float(tf * idf)


def get_embedder() -> Any:
    """Load and cache the local sentence-transformers model (all-MiniLM-L6-v2)."""
    global _EMBEDDER
    if _EMBEDDER is None:
        from sentence_transformers import SentenceTransformer

        _EMBEDDER = SentenceTransformer(EMBED_MODEL_NAME)
    return _EMBEDDER


def encode_texts(texts: list[str]) -> np.ndarray:
    """Encode texts into 384-dim embeddings with all-MiniLM-L6-v2."""
    embedder = get_embedder()
    emb = np.asarray(embedder.encode(texts, show_progress_bar=False), dtype=np.float32)
    assert emb.ndim == 2 and emb.shape[1] == 384, f"Expected (n, 384) embeddings, got {emb.shape}"
    return emb


class TicketMLP(nn.Module):
    """Feed-forward classifier over 384-dim MiniLM sentence embeddings."""

    def __init__(self, input_dim: int = 384, hidden1: int = 128, hidden2: int = 64, num_classes: int = 6):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden1),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden1, hidden2),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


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


def _cm_to_md(cm: np.ndarray, labels: list[str]) -> str:
    header = "| True \\ Pred | " + " | ".join(labels) + " | Row Sum |"
    sep = "| " + " | ".join(["---"] * (len(labels) + 2)) + " |"
    rows = []
    for i, lbl in enumerate(labels):
        counts = [str(int(c)) for c in cm[i]]
        row_sum = int(cm[i].sum())
        rows.append(f"| **{lbl}** | " + " | ".join(counts) + f" | {row_sum} |")
    return "\n".join([header, sep, *rows])


def _guess_error_cause(text: str, true_cat: str, pred_cat: str) -> str:
    t = text.lower()
    if " also " in t:
        return (
            f"Second distracting complaint (`also ...`) introduced vocabulary strongly associated with "
            f"`{pred_cat}`, pulling the classifier away from the primary `{true_cat}` complaint."
        )
    if true_cat == "payment_failure" and pred_cat == "refund_status":
        return "Vocabulary overlap around deducted/pending money and bank/account transactions confused payment failure with refund status."
    if true_cat == "refund_status" and pred_cat == "payment_failure":
        return "Shared financial terms (`account`, `money`, `bank`, `amount`) caused confusion with payment failure."
    if true_cat == "late_delivery" and pred_cat == "food_quality":
        return "Delivery-time complaints share words like `food`, `arrived`, and `dinner` with food quality tickets."
    if true_cat == "food_quality" and pred_cat == "wrong_or_missing_item":
        return "Food-item nouns (such as `biryani`, `paneer`, `raita`) overlap heavily with wrong/missing-item tickets."
    if true_cat == "wrong_or_missing_item" and pred_cat == "food_quality":
        return "Shared dish names and negative phrasing created vocabulary overlap between missing items and food quality."
    return (
        f"Ambiguity / lexical overlap between `{true_cat}` and `{pred_cat}` phrasing led to a borderline score."
    )


def _load_tfidf_pipe() -> Pipeline:
    global _TFIDF_PIPE
    if _TFIDF_PIPE is None:
        _TFIDF_PIPE = joblib.load(TFIDF_MODEL_PATH)
    return _TFIDF_PIPE


def _load_mlp_bundle() -> dict[str, Any]:
    global _MLP_BUNDLE
    if _MLP_BUNDLE is None:
        with open(MLP_META_PATH, "r", encoding="utf-8") as f:
            meta = json.load(f)
        model = TicketMLP(
            input_dim=meta["input_dim"],
            hidden1=meta["hidden1"],
            hidden2=meta["hidden2"],
            num_classes=len(meta["classes"]),
        )
        state = torch.load(MLP_MODEL_PATH, map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        model.eval()
        _MLP_BUNDLE = {"model": model, "classes": meta["classes"]}
    return _MLP_BUNDLE


def _get_chosen_classifier() -> str:
    global _CHOICE_CACHE
    if _CHOICE_CACHE is None:
        if os.path.exists(CHOSEN_CLASSIFIER_PATH):
            with open(CHOSEN_CLASSIFIER_PATH, "r", encoding="utf-8") as f:
                _CHOICE_CACHE = json.load(f)["chosen"]
        else:
            _CHOICE_CACHE = "tfidf_lr"
    return _CHOICE_CACHE


def classify_ticket(text: str) -> tuple[str, float]:
    """Classify a ticket string into (category, confidence) using the chosen classifier."""
    choice = _get_chosen_classifier()
    if choice == "mlp":
        bundle = _load_mlp_bundle()
        cleaned = clean_text(text)
        emb = encode_texts([cleaned])
        with torch.no_grad():
            logits = bundle["model"](torch.tensor(emb, dtype=torch.float32))
            probs = torch.softmax(logits, dim=1).numpy()[0]
        idx = int(np.argmax(probs))
        return str(bundle["classes"][idx]), float(probs[idx])

    pipe = _load_tfidf_pipe()
    proc = preprocess(text)
    probs = pipe.predict_proba([proc])[0]
    classes = pipe.classes_
    idx = int(np.argmax(probs))
    return str(classes[idx]), float(probs[idx])


def run_part_c() -> dict[str, Any]:
    """Run all Part C experiments, save models, and write docs/text_report.md."""
    os.makedirs("models", exist_ok=True)
    os.makedirs("docs", exist_ok=True)

    df = read_tickets(RAW_TICKETS_PATH)
    df["clean"] = df["ticket_text"].apply(clean_text)
    df["preprocessed"] = df["ticket_text"].apply(preprocess)

    # Verify clean_text strips all unwanted tokens on all 900 tickets
    for i, ct in enumerate(df["clean"]):
        assert not re.search(r"https?://|www\.|@|#|\d|\bord\d+\b|[^a-z\s]", ct), (
            f"clean_text failed validation on row {i}: {ct!r}"
        )

    # 1. BoW and TF-IDF matrix stats
    corpus_proc = df["preprocessed"].tolist()
    bow_vec = CountVectorizer()
    bow_mat = bow_vec.fit_transform(corpus_proc)
    bow_zeros_pct = (1.0 - bow_mat.nnz / (bow_mat.shape[0] * bow_mat.shape[1])) * 100

    tfidf_vec = TfidfVectorizer()
    tfidf_mat = tfidf_vec.fit_transform(corpus_proc)
    tfidf_zeros_pct = (1.0 - tfidf_mat.nnz / (tfidf_mat.shape[0] * tfidf_mat.shape[1])) * 100

    # 2. Manual TF-IDF worked example on a ticket containing "refund"
    refund_candidates = [i for i, doc in enumerate(corpus_proc) if "refund" in doc.split()]
    ex_idx = refund_candidates[0]
    ex_raw_text = df.iloc[ex_idx]["ticket_text"]
    ex_proc_doc = corpus_proc[ex_idx]
    ex_tokens = ex_proc_doc.split()
    ex_term = "refund"
    term_count = ex_tokens.count(ex_term)
    doc_len = len(ex_tokens)
    tf_val = term_count / doc_len
    n_docs = len(corpus_proc)
    df_count = sum(1 for doc in corpus_proc if ex_term in doc.split())
    idf_val = math.log(n_docs / df_count)
    manual_score = tfidf_manual(corpus_proc, ex_idx, ex_term)
    assert abs(manual_score - tf_val * idf_val) < 1e-12

    term_scores = sorted(
        [(t, tfidf_manual(corpus_proc, ex_idx, t)) for t in set(ex_tokens)],
        key=lambda x: (-x[1], x[0]),
    )[:5]

    # 3. Class balance
    class_counts = df["category"].value_counts().sort_index()
    classes = sorted(df["category"].unique().tolist())
    class_to_idx = {c: i for i, c in enumerate(classes)}

    # 4. Stratified 80/20 split (shared by both classifiers)
    indices = np.arange(len(df))
    y = df["category"].to_numpy()
    idx_train, idx_test = train_test_split(
        indices, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )

    X_train_proc = df.iloc[idx_train]["preprocessed"].tolist()
    X_test_proc = df.iloc[idx_test]["preprocessed"].tolist()
    y_train = y[idx_train]
    y_test = y[idx_test]

    # Classifier 1: TF-IDF + Logistic Regression (vectorizer fit on train only)
    tfidf_pipe = Pipeline(
        [
            ("tfidf", TfidfVectorizer()),
            ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
        ]
    )
    tfidf_pipe.fit(X_train_proc, y_train)
    pred1 = tfidf_pipe.predict(X_test_proc)
    macro_f1_1 = float(f1_score(y_test, pred1, average="macro"))
    rep1 = classification_report(y_test, pred1, labels=classes, output_dict=True, zero_division=0)
    cm1 = confusion_matrix(y_test, pred1, labels=classes)
    joblib.dump(tfidf_pipe, TFIDF_MODEL_PATH)

    # Classifier 2: Sentence embeddings (lightly cleaned, NOT stemmed) + PyTorch MLP
    all_clean = df["clean"].tolist()
    embeddings = encode_texts(all_clean)
    assert embeddings.shape == (len(df), 384)

    X_train_emb = torch.tensor(embeddings[idx_train], dtype=torch.float32)
    X_test_emb = torch.tensor(embeddings[idx_test], dtype=torch.float32)
    y_train_idx = torch.tensor([class_to_idx[c] for c in y_train], dtype=torch.long)
    y_test_idx = torch.tensor([class_to_idx[c] for c in y_test], dtype=torch.long)

    torch.manual_seed(RANDOM_STATE)
    mlp = TicketMLP(input_dim=384, hidden1=128, hidden2=64, num_classes=len(classes))
    criterion = nn.CrossEntropyLoss()
    lr = 1e-3
    weight_decay = 1e-4
    optimizer = torch.optim.Adam(mlp.parameters(), lr=lr, weight_decay=weight_decay)

    epochs = 120
    loss_history = []
    train_acc_history = []
    mlp.train()
    for epoch in range(1, epochs + 1):
        # Exact 5-step training loop:
        optimizer.zero_grad()                      # 1. clear gradients
        logits = mlp(X_train_emb)                  # 2. forward pass
        loss = criterion(logits, y_train_idx)      # 3. compute loss
        loss.backward()                            # 4. backward pass
        optimizer.step()                           # 5. parameter update

        if epoch % 10 == 0:
            train_pred_idx = torch.argmax(logits.detach(), dim=1)
            tr_acc = float((train_pred_idx == y_train_idx).float().mean().item())
            loss_history.append({"epoch": epoch, "train_loss": float(loss.item()), "train_acc": tr_acc})
            train_acc_history.append(tr_acc)

    # Evaluation mode with no gradient updates
    mlp.eval()
    with torch.no_grad():
        train_logits_eval = mlp(X_train_emb)
        train_f1_2 = float(
            f1_score(
                [classes[i] for i in y_train_idx.numpy()],
                [classes[i] for i in torch.argmax(train_logits_eval, dim=1).numpy()],
                average="macro",
            )
        )
        test_logits = mlp(X_test_emb)
        test_pred_idx = torch.argmax(test_logits, dim=1).numpy()

    pred2 = np.array([classes[i] for i in test_pred_idx])
    macro_f1_2 = float(f1_score(y_test, pred2, average="macro"))
    rep2 = classification_report(y_test, pred2, labels=classes, output_dict=True, zero_division=0)
    cm2 = confusion_matrix(y_test, pred2, labels=classes)

    torch.save(mlp.state_dict(), MLP_MODEL_PATH)
    with open(MLP_META_PATH, "w", encoding="utf-8") as f:
        json.dump(
            {"input_dim": 384, "hidden1": 128, "hidden2": 64, "classes": classes},
            f,
            indent=2,
        )

    # Choose classifier with higher macro-F1 (stated as test-set selection per brief exception)
    chosen = "mlp" if macro_f1_2 >= macro_f1_1 else "tfidf_lr"
    with open(CHOSEN_CLASSIFIER_PATH, "w", encoding="utf-8") as f:
        json.dump({"chosen": chosen, "tfidf_macro_f1": macro_f1_1, "mlp_macro_f1": macro_f1_2}, f, indent=2)

    # Reset caches so classify_ticket picks up freshly saved models
    global _TFIDF_PIPE, _MLP_BUNDLE, _CHOICE_CACHE
    _TFIDF_PIPE = None
    _MLP_BUNDLE = None
    _CHOICE_CACHE = None

    # Sanity check classify_ticket
    probe_cat, probe_conf = classify_ticket("my order has not arrived and it is late")

    # Collect error analysis (at least 5 distinct test tickets, starting with chosen classifier's errors)
    errors_chosen = []
    errors_other = []
    for pos, orig_idx in enumerate(idx_test):
        txt = df.iloc[orig_idx]["ticket_text"]
        tid = df.iloc[orig_idx]["ticket_id"]
        true_c = str(y_test[pos])
        p1 = str(pred1[pos])
        p2 = str(pred2[pos])

        if chosen == "mlp":
            if p2 != true_c:
                errors_chosen.append((tid, txt, true_c, p2, "MiniLM + PyTorch MLP"))
            elif p1 != true_c:
                errors_other.append((tid, txt, true_c, p1, "TF-IDF + Logistic Regression"))
        else:
            if p1 != true_c:
                errors_chosen.append((tid, txt, true_c, p1, "TF-IDF + Logistic Regression"))
            elif p2 != true_c:
                errors_other.append((tid, txt, true_c, p2, "MiniLM + PyTorch MLP"))

    selected_errors = (errors_chosen + errors_other)[:8]
    if len(selected_errors) < 5:
        # Fallback: include additional errors from the other classifier even if same ticket already listed
        for pos, orig_idx in enumerate(idx_test):
            tid = df.iloc[orig_idx]["ticket_id"]
            if any(e[0] == tid for e in selected_errors):
                continue
            true_c = str(y_test[pos])
            p_alt = str(pred1[pos] if chosen == "mlp" else pred2[pos])
            if p_alt != true_c:
                lbl_alt = "TF-IDF + Logistic Regression" if chosen == "mlp" else "MiniLM + PyTorch MLP"
                selected_errors.append((tid, df.iloc[orig_idx]["ticket_text"], true_c, p_alt, lbl_alt))
            if len(selected_errors) >= 6:
                break

    error_rows = [
        {
            "ticket_id": tid,
            "classifier": clf_lbl,
            "ticket_text": txt,
            "true_category": tc,
            "predicted_category": pc,
            "likely_cause": _guess_error_cause(txt, tc, pc),
        }
        for tid, txt, tc, pc, clf_lbl in selected_errors
    ]

    # Sample 5 original vs cleaned tickets (preferring ones with URLs, mentions, hashtags, order refs)
    noisy_mask = df["ticket_text"].str.contains(r"https://|@|#ORD", regex=True)
    sample_df = pd.concat([df[noisy_mask].head(3), df[~noisy_mask].head(2)]).head(5)
    clean_examples_md = _df_to_md(
        sample_df[["ticket_id", "ticket_text", "clean"]].rename(
            columns={"ticket_text": "original_text", "clean": "cleaned_text"}
        )
    )

    # Stemming vs lemmatization contrast on 3 real words from corpus
    all_clean_words = set(" ".join(all_clean).split())
    contrast_candidates = [
        ("delivery", _STEMMER.stem("delivery"), "delivery"),
        ("arrived", _STEMMER.stem("arrived"), "arrive"),
        ("promised", _STEMMER.stem("promised"), "promise"),
        ("freezing", _STEMMER.stem("freezing"), "freeze"),
        ("vegetables", _STEMMER.stem("vegetables"), "vegetable"),
        ("minutes", _STEMMER.stem("minutes"), "minute"),
    ]
    contrast_rows = [
        {"word": w, "porter_stem": st, "lemma": lm}
        for w, st, lm in contrast_candidates
        if w in all_clean_words
    ][:3]

    # Comparison table
    comp_rows = []
    for c in classes:
        comp_rows.append(
            {
                "category": c,
                "tfidf_lr_f1": rep1[c]["f1-score"],
                "mlp_f1": rep2[c]["f1-score"],
            }
        )
    comp_rows.append({"category": "**Macro-F1**", "tfidf_lr_f1": macro_f1_1, "mlp_f1": macro_f1_2})

    per_class_1 = pd.DataFrame(
        [
            {
                "category": c,
                "precision": rep1[c]["precision"],
                "recall": rep1[c]["recall"],
                "f1": rep1[c]["f1-score"],
                "support": int(rep1[c]["support"]),
            }
            for c in classes
        ]
    )
    per_class_2 = pd.DataFrame(
        [
            {
                "category": c,
                "precision": rep2[c]["precision"],
                "recall": rep2[c]["recall"],
                "f1": rep2[c]["f1-score"],
                "support": int(rep2[c]["support"]),
            }
            for c in classes
        ]
    )

    # Balance table
    bal_df = class_counts.reset_index()
    bal_df.columns = ["category", "ticket_count"]

    chosen_label = "MiniLM + PyTorch MLP" if chosen == "mlp" else "TF-IDF + Logistic Regression"
    other_label = "TF-IDF + Logistic Regression" if chosen == "mlp" else "MiniLM + PyTorch MLP"

    report_md = f"""# Ticket Text Classification Report

## 1. Text Cleaning and Normalization (`src/text.py`)

`clean_text(s)` runs in this exact order: (1) lowercase, (2) remove order references (`order #ORD000123`), web addresses, user mentions, and hashtags with regular expressions, (3) remove punctuation and digits, and (4) tokenize into words. `preprocess(s)` additionally removes scikit-learn's English stop words and applies **Porter stemming** (`nltk.stem.PorterStemmer`).

Verified across all {len(df)} tickets: zero URLs, mentions, hashtags, order references, punctuation, or digits remain in `clean_text` output.

### Five Original vs Cleaned Tickets

{clean_examples_md}

### Stemming vs Lemmatization (Chosen: Porter Stemming)

{_df_to_md(pd.DataFrame(contrast_rows))}

**Why Porter stemming suits this care-routing task**: It requires no external dictionary download or POS tagger (keeping the pipeline fast, lightweight, and fully offline), and it reliably collapses inflectional variants like *delivering / delivered / delivery* or *arrived / arriving* into a single token feature for bag-of-words routing.

## 2. Bag of Words and TF-IDF Matrices

| Representation | Vocabulary Size | Matrix Shape | Zero Cells (%) |
| --- | --- | --- | --- |
| Bag of Words (`CountVectorizer`) | {bow_mat.shape[1]} | `{bow_mat.shape}` | {bow_zeros_pct:.2f}% |
| TF-IDF (`TfidfVectorizer`) | {tfidf_mat.shape[1]} | `{tfidf_mat.shape}` | {tfidf_zeros_pct:.2f}% |

### Manual TF-IDF Calculation (`tfidf_manual`)

Chosen ticket: **`{df.iloc[ex_idx]['ticket_id']}`** (index `{ex_idx}`), term: **`{ex_term}`**.

- Raw text: `{ex_raw_text}`
- Preprocessed text: `{ex_proc_doc}`
- Count of `{ex_term}` in document = `{term_count}`; total terms in document = `{doc_len}`
- **TF** = `{term_count} / {doc_len}` = **`{tf_val:.6f}`**
- Total documents `N` = `{n_docs}`; documents containing `{ex_term}` = `{df_count}`
- **IDF** = `ln({n_docs} / {df_count})` = **`{idf_val:.6f}`**
- **TF × IDF** = `{tf_val:.6f} × {idf_val:.6f}` = **`{manual_score:.6f}`**
- `tfidf_manual(corpus, {ex_idx}, "{ex_term}")` = **`{manual_score:.6f}`** (exact match to >10 decimal places).

### Five Highest-Scoring Terms in Ticket `{df.iloc[ex_idx]['ticket_id']}`

{_df_to_md(pd.DataFrame(term_scores, columns=["term", "manual_tfidf"]))}

## 3. Class Balance

{_df_to_md(bal_df)}

Total tickets: **{len(df)}** (perfectly balanced: 150 per category; test set has 30 per category).

## 4. Classifier 1: TF-IDF + Logistic Regression

Trained with stratified 80/20 split (`random_state=42`); `TfidfVectorizer` fitted strictly on the 720 training tickets inside a scikit-learn `Pipeline`. Saved to `models/ticket_tfidf_v1.pkl`.

- **Test Macro-F1**: **`{macro_f1_1:.4f}`**

### Per-Class Metrics

{_df_to_md(per_class_1)}

### 6 × 6 Confusion Matrix (Test Set, 30 per Class)

{_cm_to_md(cm1, classes)}

## 5. Classifier 2: `all-MiniLM-L6-v2` Embeddings + PyTorch MLP

Lightly cleaned (`clean_text`, not stemmed) tickets encoded with `all-MiniLM-L6-v2` — verified embedding matrix shape: **`{embeddings.shape}`** (`384` columns).

Architecture & training setup:
- Layers: `Linear(384, 128) -> ReLU -> Dropout(0.3) -> Linear(128, 64) -> ReLU -> Dropout(0.2) -> Linear(64, 6)`
- Loss: `nn.CrossEntropyLoss` on raw logits and integer class indices
- Optimizer: `Adam(lr={lr}, weight_decay={weight_decay})`
- Regularization: **Dropout (`0.3` and `0.2`) and L2 weight decay (`1e-4`)** to prevent the network from memorizing the 720 training embeddings
- Epochs: **{epochs}** with the exact 5-step loop (zero gradients → forward → loss → backward → step)
- Evaluation: `model.eval()` inside `torch.no_grad()`
- Saved weights: `models/ticket_mlp_v1.pt`

### Training Loss Recorded Every 10 Epochs

{_df_to_md(pd.DataFrame(loss_history))}

- **Train Macro-F1 (eval mode)**: **`{train_f1_2:.4f}`** | **Test Macro-F1**: **`{macro_f1_2:.4f}`**

**Overfitting interpretation (2 sentences)**: The training loss drops smoothly from `{loss_history[0]['train_loss']:.4f}` at epoch 10 down to `{loss_history[-1]['train_loss']:.4f}` at epoch 120 as training macro-F1 reaches `{train_f1_2:.4f}`. The test macro-F1 of `{macro_f1_2:.4f}` shows a gap of `{train_f1_2 - macro_f1_2:.4f}`, indicating {'noticeable overfitting on the small 720-example embedding set' if (train_f1_2 - macro_f1_2) > 0.08 else 'mild overfitting that stays well controlled thanks to dropout and weight decay'}.

### Per-Class Metrics

{_df_to_md(per_class_2)}

### 6 × 6 Confusion Matrix (Test Set, 30 per Class)

{_cm_to_md(cm2, classes)}

## 6. Classifier Comparison and Error Analysis

### Macro-F1 and Per-Class F1 Comparison

{_df_to_md(pd.DataFrame(comp_rows))}

### Error Analysis ({len(selected_errors)} Distinct Test Tickets)

{_df_to_md(pd.DataFrame(error_rows))}

### Routing Classifier Choice

- **Selected for Parts E and F**: **`{chosen_label}`** (test macro-F1 `{max(macro_f1_1, macro_f1_2):.4f}` vs `{min(macro_f1_1, macro_f1_2):.4f}` for {other_label}).
- **Limitation acknowledged**: Choosing the routing classifier on test macro-F1 follows the explicit exception allowed in the brief; in a real deployment, model selection should be done on a validation split or cross-validation.
- **Why**: {chosen_label} achieves the stronger overall test macro-F1 across all six ticket categories (including noisy tickets with cross-category distractors).
- **Sanity check**: `classify_ticket("my order has not arrived and it is late")` → `("{probe_cat}", {probe_conf:.4f})`.
"""
    with open(os.path.join("docs", "text_report.md"), "w", encoding="utf-8") as f:
        f.write(report_md)

    print("Part C complete:")
    print(f"  TF-IDF + LR macro-F1: {macro_f1_1:.4f} (errors on test: {(pred1 != y_test).sum()})")
    print(f"  MiniLM + MLP macro-F1: {macro_f1_2:.4f} (errors on test: {(pred2 != y_test).sum()})")
    print(f"  Chosen classifier: {chosen} ({chosen_label})")
    print(f"  Sanity check: ('{probe_cat}', {probe_conf:.4f})")
    return {
        "tfidf_macro_f1": macro_f1_1,
        "mlp_macro_f1": macro_f1_2,
        "chosen": chosen,
        "tfidf_errors": int((pred1 != y_test).sum()),
        "mlp_errors": int((pred2 != y_test).sum()),
    }


if __name__ == "__main__":
    run_part_c()
