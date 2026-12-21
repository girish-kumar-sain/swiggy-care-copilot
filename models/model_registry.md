# Model Registry

| Version | File Name | Training Data File | Model Type | Key Hyperparameters | Test ROC AUC | Test F1 (thr=0.50) | Test F1 (thr=0.20) | Date |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| v1 | `models/model_v1.pkl` | `data/processed/orders_model.csv` | Logistic Regression (untuned baseline) | `alpha=1.0, l1_ratio=0.0, solver=lbfgs, max_iter=2000` | 0.7909 | 0.3429 | — | 2026-12-21 |
| v2 | `models/model_v2.pkl` | `data/processed/orders_model.csv` | Tuned XGBoost (champion) | `n_estimators=200, max_depth=4, learning_rate=0.01, subsample=0.8, colsample_bytree=1.0, min_child_weight=7` | 0.7844 | 0.3168 | 0.4176 | 2026-12-21 |

Notes:
- Active serving model: `v2` (`models/model_v2.pkl`) with decision threshold `RISK_THRESHOLD = 0.2`.
- Both models are scikit-learn `Pipeline` objects expecting the ordered feature matrix defined in `models/model_meta.json` (`40` columns).
