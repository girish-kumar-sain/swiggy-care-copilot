# Ticket Text Classification Report

## 1. Text Cleaning and Normalization (`src/text.py`)

`clean_text(s)` runs in this exact order: (1) lowercase, (2) remove order references (`order #ORD000123`), web addresses, user mentions, and hashtags with regular expressions, (3) remove punctuation and digits, and (4) tokenize into words. `preprocess(s)` additionally removes scikit-learn's English stop words and applies **Porter stemming** (`nltk.stem.PorterStemmer`).

Verified across all 900 tickets: zero URLs, mentions, hashtags, order references, punctuation, or digits remain in `clean_text` output.

### Five Original vs Cleaned Tickets

| ticket_id | original_text | cleaned_text |
| --- | --- | --- |
| T0261 | incomplete order delivered, the raita is absent https://help.example.com/t/6474 | incomplete order delivered the raita is absent |
| T0471 | cancelled my order last week and the money has not returned, please help https://help.example.com/t/5162 | cancelled my order last week and the money has not returned please help |
| T0542 | how many more days will the refund take to reflect, also why is my dinner so delayed, please help order #ORD003456 | how many more days will the refund take to reflect also why is my dinner so delayed please help |
| T0545 | I was promised a refund but nothing has come back to my account, very disappointed!!! | i was promised a refund but nothing has come back to my account very disappointed |
| T0161 | GOT PANEER INSTEAD OF CHICKEN, WRONG ITEM DELIVERED, THIS IS URGENT | got paneer instead of chicken wrong item delivered this is urgent |

### Stemming vs Lemmatization (Chosen: Porter Stemming)

| word | porter_stem | lemma |
| --- | --- | --- |
| delivery | deliveri | delivery |
| arrived | arriv | arrive |
| promised | promis | promise |

**Why Porter stemming suits this care-routing task**: It requires no external dictionary download or POS tagger (keeping the pipeline fast, lightweight, and fully offline), and it reliably collapses inflectional variants like *delivering / delivered / delivery* or *arrived / arriving* into a single token feature for bag-of-words routing.

## 2. Bag of Words and TF-IDF Matrices

| Representation | Vocabulary Size | Matrix Shape | Zero Cells (%) |
| --- | --- | --- | --- |
| Bag of Words (`CountVectorizer`) | 170 | `(900, 170)` | 96.13% |
| TF-IDF (`TfidfVectorizer`) | 170 | `(900, 170)` | 96.13% |

### Manual TF-IDF Calculation (`tfidf_manual`)

Chosen ticket: **`T0545`** (index `0`), term: **`refund`**.

- Raw text: `I was promised a refund but nothing has come back to my account, very disappointed!!!`
- Preprocessed text: `promis refund come account disappoint`
- Count of `refund` in document = `1`; total terms in document = `5`
- **TF** = `1 / 5` = **`0.200000`**
- Total documents `N` = `900`; documents containing `refund` = `129`
- **IDF** = `ln(900 / 129)` = **`1.942582`**
- **TF × IDF** = `0.200000 × 1.942582` = **`0.388516`**
- `tfidf_manual(corpus, 0, "refund")` = **`0.388516`** (exact match to >10 decimal places).

### Five Highest-Scoring Terms in Ticket `T0545`

| term | manual_tfidf |
| --- | --- |
| come | 0.7167 |
| promis | 0.5627 |
| account | 0.5225 |
| disappoint | 0.5079 |
| refund | 0.3885 |

## 3. Class Balance

| category | ticket_count |
| --- | --- |
| app_or_account | 150 |
| food_quality | 150 |
| late_delivery | 150 |
| payment_failure | 150 |
| refund_status | 150 |
| wrong_or_missing_item | 150 |

Total tickets: **900** (perfectly balanced: 150 per category; test set has 30 per category).

## 4. Classifier 1: TF-IDF + Logistic Regression

Trained with stratified 80/20 split (`random_state=42`); `TfidfVectorizer` fitted strictly on the 720 training tickets inside a scikit-learn `Pipeline`. Saved to `models/ticket_tfidf_v1.pkl`.

- **Test Macro-F1**: **`0.9500`**

### Per-Class Metrics

| category | precision | recall | f1 | support |
| --- | --- | --- | --- | --- |
| app_or_account | 0.9032 | 0.9333 | 0.9180 | 30 |
| food_quality | 1.0000 | 0.9333 | 0.9655 | 30 |
| late_delivery | 0.9355 | 0.9667 | 0.9508 | 30 |
| payment_failure | 0.9375 | 1.0000 | 0.9677 | 30 |
| refund_status | 1.0000 | 0.9000 | 0.9474 | 30 |
| wrong_or_missing_item | 0.9355 | 0.9667 | 0.9508 | 30 |

### 6 × 6 Confusion Matrix (Test Set, 30 per Class)

| True \ Pred | app_or_account | food_quality | late_delivery | payment_failure | refund_status | wrong_or_missing_item | Row Sum |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **app_or_account** | 28 | 0 | 1 | 1 | 0 | 0 | 30 |
| **food_quality** | 1 | 28 | 0 | 0 | 0 | 1 | 30 |
| **late_delivery** | 1 | 0 | 29 | 0 | 0 | 0 | 30 |
| **payment_failure** | 0 | 0 | 0 | 30 | 0 | 0 | 30 |
| **refund_status** | 1 | 0 | 0 | 1 | 27 | 1 | 30 |
| **wrong_or_missing_item** | 0 | 0 | 1 | 0 | 0 | 29 | 30 |

## 5. Classifier 2: `all-MiniLM-L6-v2` Embeddings + PyTorch MLP

Lightly cleaned (`clean_text`, not stemmed) tickets encoded with `all-MiniLM-L6-v2` — verified embedding matrix shape: **`(900, 384)`** (`384` columns).

Architecture & training setup:
- Layers: `Linear(384, 128) -> ReLU -> Dropout(0.3) -> Linear(128, 64) -> ReLU -> Dropout(0.2) -> Linear(64, 6)`
- Loss: `nn.CrossEntropyLoss` on raw logits and integer class indices
- Optimizer: `Adam(lr=0.001, weight_decay=0.0001)`
- Regularization: **Dropout (`0.3` and `0.2`) and L2 weight decay (`1e-4`)** to prevent the network from memorizing the 720 training embeddings
- Epochs: **120** with the exact 5-step loop (zero gradients → forward → loss → backward → step)
- Evaluation: `model.eval()` inside `torch.no_grad()`
- Saved weights: `models/ticket_mlp_v1.pt`

### Training Loss Recorded Every 10 Epochs

| epoch | train_loss | train_acc |
| --- | --- | --- |
| 10.0000 | 1.7321 | 0.7319 |
| 20.0000 | 1.5819 | 0.7931 |
| 30.0000 | 1.2944 | 0.8056 |
| 40.0000 | 0.8990 | 0.8403 |
| 50.0000 | 0.5608 | 0.9056 |
| 60.0000 | 0.3504 | 0.9333 |
| 70.0000 | 0.2316 | 0.9472 |
| 80.0000 | 0.1605 | 0.9611 |
| 90.0000 | 0.1385 | 0.9639 |
| 100.0000 | 0.1201 | 0.9611 |
| 110.0000 | 0.0952 | 0.9722 |
| 120.0000 | 0.0832 | 0.9833 |

- **Train Macro-F1 (eval mode)**: **`0.9889`** | **Test Macro-F1**: **`0.9722`**

**Overfitting interpretation (2 sentences)**: The training loss drops smoothly from `1.7321` at epoch 10 down to `0.0832` at epoch 120 as training macro-F1 reaches `0.9889`. The test macro-F1 of `0.9722` shows a gap of `0.0167`, indicating mild overfitting that stays well controlled thanks to dropout and weight decay.

### Per-Class Metrics

| category | precision | recall | f1 | support |
| --- | --- | --- | --- | --- |
| app_or_account | 0.9667 | 0.9667 | 0.9667 | 30 |
| food_quality | 1.0000 | 0.9667 | 0.9831 | 30 |
| late_delivery | 1.0000 | 1.0000 | 1.0000 | 30 |
| payment_failure | 0.9677 | 1.0000 | 0.9836 | 30 |
| refund_status | 0.9333 | 0.9333 | 0.9333 | 30 |
| wrong_or_missing_item | 0.9667 | 0.9667 | 0.9667 | 30 |

### 6 × 6 Confusion Matrix (Test Set, 30 per Class)

| True \ Pred | app_or_account | food_quality | late_delivery | payment_failure | refund_status | wrong_or_missing_item | Row Sum |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **app_or_account** | 29 | 0 | 0 | 1 | 0 | 0 | 30 |
| **food_quality** | 0 | 29 | 0 | 0 | 1 | 0 | 30 |
| **late_delivery** | 0 | 0 | 30 | 0 | 0 | 0 | 30 |
| **payment_failure** | 0 | 0 | 0 | 30 | 0 | 0 | 30 |
| **refund_status** | 1 | 0 | 0 | 0 | 28 | 1 | 30 |
| **wrong_or_missing_item** | 0 | 0 | 0 | 0 | 1 | 29 | 30 |

## 6. Classifier Comparison and Error Analysis

### Macro-F1 and Per-Class F1 Comparison

| category | tfidf_lr_f1 | mlp_f1 |
| --- | --- | --- |
| app_or_account | 0.9180 | 0.9667 |
| food_quality | 0.9655 | 0.9831 |
| late_delivery | 0.9508 | 1.0000 |
| payment_failure | 0.9677 | 0.9836 |
| refund_status | 0.9474 | 0.9333 |
| wrong_or_missing_item | 0.9508 | 0.9667 |
| **Macro-F1** | 0.9500 | 0.9722 |

### Error Analysis (8 Distinct Test Tickets)

| ticket_id | classifier | ticket_text | true_category | predicted_category | likely_cause |
| --- | --- | --- | --- | --- | --- |
| T0596 | MiniLM + PyTorch MLP | Cancelled my order last week and the money has not returned, also they packed the wrong item and forgot the extra side, this is urgent!!! | refund_status | wrong_or_missing_item | Second distracting complaint (`also ...`) introduced vocabulary strongly associated with `wrong_or_missing_item`, pulling the classifier away from the primary `refund_status` complaint. |
| T0273 | MiniLM + PyTorch MLP | the masala dosa I paid for is missing in the delivery, also I was promised a refund but nothing has come back to my account | wrong_or_missing_item | refund_status | Second distracting complaint (`also ...`) introduced vocabulary strongly associated with `refund_status`, pulling the classifier away from the primary `wrong_or_missing_item` complaint. |
| T0514 | MiniLM + PyTorch MLP | cancelled my order last week and the money has not returned, also the app crashes every time I open the cart, thanks order #ORD000755 @support #worstservice | refund_status | app_or_account | Second distracting complaint (`also ...`) introduced vocabulary strongly associated with `app_or_account`, pulling the classifier away from the primary `refund_status` complaint. |
| T0646 | MiniLM + PyTorch MLP | The food was cold and tasted stale when it arrived, also i was promised a refund but nothing has come back to my account, this is urgent!!! | food_quality | refund_status | Second distracting complaint (`also ...`) introduced vocabulary strongly associated with `refund_status`, pulling the classifier away from the primary `food_quality` complaint. |
| T0756 | MiniLM + PyTorch MLP | unable to update my delivery address in the application, also the wallet payment did not go through yet money is gone order #ORD001761 | app_or_account | payment_failure | Second distracting complaint (`also ...`) introduced vocabulary strongly associated with `payment_failure`, pulling the classifier away from the primary `app_or_account` complaint. |
| T0547 | TF-IDF + Logistic Regression | refund shows processed but I have not received it in my bank, also transaction declined error but balance reduced, thanks | refund_status | payment_failure | Second distracting complaint (`also ...`) introduced vocabulary strongly associated with `payment_failure`, pulling the classifier away from the primary `refund_status` complaint. |
| T0177 | TF-IDF + Logistic Regression | MY COLD COFFEE WAS NOT IN THE PACKAGE AT ALL, ALSO THE DELIVERY PARTNER IS TAKING FOREVER AND THE TRACKER IS STUCK order #ORD000288 @support #worstservice | wrong_or_missing_item | late_delivery | Second distracting complaint (`also ...`) introduced vocabulary strongly associated with `late_delivery`, pulling the classifier away from the primary `wrong_or_missing_item` complaint. |
| T0744 | TF-IDF + Logistic Regression | FOUND A HAIR IN MY BUTTER NAAN, THIS IS UNHYGIENIC, ALSO THE APP CRASHES EVERY TIME I OPEN THE CART | food_quality | app_or_account | Second distracting complaint (`also ...`) introduced vocabulary strongly associated with `app_or_account`, pulling the classifier away from the primary `food_quality` complaint. |

### Routing Classifier Choice

- **Selected for Parts E and F**: **`MiniLM + PyTorch MLP`** (test macro-F1 `0.9722` vs `0.9500` for TF-IDF + Logistic Regression).
- **Limitation acknowledged**: Choosing the routing classifier on test macro-F1 follows the explicit exception allowed in the brief; in a real deployment, model selection should be done on a validation split or cross-validation.
- **Why**: MiniLM + PyTorch MLP achieves the stronger overall test macro-F1 across all six ticket categories (including noisy tickets with cross-category distractors).
- **Sanity check**: `classify_ticket("my order has not arrived and it is late")` → `("late_delivery", 0.9916)`.
