# Part 3 — Churn Prediction Model & Model Card

D2C Customer Churn Capstone, Part 3 of 4. Trains and evaluates a 60-day churn prediction model, selects a business-justified decision threshold, performs error analysis with specific customer examples, and documents the model in a full model card.

## Repository Contents

```
.
├── churn_model.ipynb       # Full modeling notebook — pre-run with outputs
├── model.pkl                # Final saved model (sklearn Pipeline: preprocessing + Gradient Boosting)
├── metrics.json             # All metrics for both models, both splits, both thresholds
├── error_analysis.md        # False positive / false negative analysis with 14+60 specific customer IDs
├── model_card.md            # Intended use, data, performance, limitations, ethics, monitoring
├── charts/                  # 5 saved chart PNGs (ROC, PR curve, confusion matrix, threshold tradeoff, feature importance)
├── artifacts/                # Supporting outputs: baseline model, per-customer test predictions, FP/FN CSVs
├── data/                     # Input CSVs
└── requirements.txt
```

## How to Run

```bash
python -m venv venv
source venv/bin/activate        # on Windows: venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook churn_model.ipynb
```

The notebook reads from the relative path `data/<file>.csv`, so run Jupyter from the repository root.

### Loading the saved model directly (without re-running the notebook)

```python
import joblib
import pandas as pd

model = joblib.load('model.pkl')   # full sklearn Pipeline: preprocessing + Gradient Boosting

# model.predict_proba(X) expects a DataFrame with the 25 raw feature columns listed below
# (categoricals as strings, numerics as-is — no manual encoding/scaling needed, the
# pipeline's ColumnTransformer handles that internally)
proba = model.predict_proba(X)[:, 1]
predicted_class = (proba >= 0.30).astype(int)   # business-selected threshold, see model_card.md
```

This is exactly how Part 4's FastAPI service loads and uses the model.

## Data & Leakage Prevention

Uses `rfm_modeling_snapshot.csv` (independently verified leakage-free in Part 1 — recency/frequency/monetary recomputed from raw `orders.csv` using only pre-snapshot rows and confirmed to match exactly). The feature set explicitly excludes `customer_id`, `snapshot_date`, `churn_next_60d` (the target), and `split` (evaluation metadata) — 25 features remain, covering customer profile, RFM behavior, support-ticket activity, and web/app engagement. Train/validation/test uses the pre-assigned `split` column (1,728 / 336 / 336).

## Models & Results (Test Set)

| Metric | Baseline: Logistic Regression | Selected: Gradient Boosting (tuned) |
|---|---:|---:|
| ROC-AUC | 0.8848 | 0.8762 |
| PR-AUC | 0.8782 | 0.8494 |
| F1 @ 0.5 threshold | 0.7892 | 0.7988 |
| F1 @ business threshold (0.30) | — | 0.8063 |
| Recall @ business threshold (0.30) | — | 0.9167 |

The stronger model (Gradient Boosting, `n_estimators=100, max_depth=2, learning_rate=0.10`, tuned via manual grid search on validation ROC-AUC) is selected as the production model, saved in `model.pkl`. The improvement over the baseline is modest but consistent across validation and test — reported honestly in `model_card.md` rather than overstated.

## Threshold: 0.30 (not the default 0.5)

Chosen by minimizing estimated business cost on the validation set: `FN_cost × false_negatives + FP_cost × false_positives`, where `FN_cost` ≈ average customer 180-day spend (₹1,180) and `FP_cost` ≈ assumed ₹150 retention-campaign touch — a ~7.9x cost asymmetry favoring recall. At this threshold, the model catches 91.7% of actual churners on the test set. Full reasoning and the cost curve are in the notebook (Section 7) and `model_card.md`.

## Error Analysis (Summary)

`error_analysis.md` covers all 14 false negatives and the 6 most confident false positives (full list of 60 in `artifacts/false_positives_test.csv`) by customer ID, with specific feature values and business-risk interpretation. Key finding: false negatives are concentrated among customers with otherwise-healthy behavioral profiles (recent orders, no complaints) who churned anyway — suggesting some churn in this dataset is driven by factors outside the available feature set, not a fixable model weakness.

## Feature Importance

`recency_days` accounts for 73.6% of the Gradient Boosting model's total feature importance, consistent with Part 1's EDA. Full ranking in the notebook (Section 9) and `model_card.md`.
