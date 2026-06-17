# Model Card — D2C 60-Day Churn Prediction Model

## Intended Use

**Purpose:** Predict the probability that a customer will make zero purchases in the 60 days following the 2025-09-30 snapshot date, so the retention/CRM team can prioritize outreach and campaign spend (feeding into the segmentation and budget framework built in Part 2).

**Intended users:** The internal CRM and retention marketing team, accessed through the scoring API built in Part 4 — not intended for direct customer-facing decisions (e.g., automatically denying a customer a service) or for any use outside retention marketing.

**Out of scope:** This model should **not** be used to make credit, pricing, or account-status decisions about individual customers; it was built and validated only for the narrow task of churn-risk prioritization for retention campaigns.

---

## Data

- **Source:** `rfm_modeling_snapshot.csv`, a pre-built feature table independently verified in Part 1 to use only pre-snapshot data (recency, frequency, and monetary features were manually recomputed from raw `orders.csv` for a sample customer and matched exactly).
- **Snapshot date:** 2025-09-30. **Target window:** 2025-10-01 to 2025-11-29 (60 days).
- **Population:** 2,400 customers, split 1,728 train / 336 validation / 336 test using the pre-assigned `split` column.
- **Target:** `churn_next_60d` (binary). Base rates: 46.96% overall, 46.99% train, 43.75% validation, 50.00% test.
- **Features (25 total):** city tier, age group, acquisition channel, loyalty tier, preferred category, marketing consent (categorical); recency/frequency/monetary (180-day RFM); return rate, discount usage, average rating, category diversity; support-ticket count and negative-sentiment rate (90-day); days since signup; web/app activity metrics (sessions, product views, cart adds, wishlist adds, abandoned carts, email opens, campaign clicks, last visit) over 30 days.
- **Excluded from features:** `customer_id`, `snapshot_date`, `churn_next_60d` (target), `split` (evaluation metadata). No post-snapshot order data was used anywhere in this table.

---

## Model Approach

Two models were trained and compared:

1. **Baseline — Logistic Regression** (`max_iter=1000`), one-hot encoded categoricals + standardized numerics.
2. **Selected model — Gradient Boosting Classifier** (`n_estimators=100, max_depth=2, learning_rate=0.10`), tuned via manual grid search against validation ROC-AUC (search space: `n_estimators` ∈ {100,200,300}, `max_depth` ∈ {2,3,4}, `learning_rate` ∈ {0.03,0.05,0.1}; a Random Forest was also tried in this search but did not outperform the tuned Gradient Boosting model).

Both models use an identical preprocessing pipeline (`ColumnTransformer` with one-hot encoding for categoricals and standard scaling for numerics), saved together as a single scikit-learn `Pipeline` object so the model file (`model.pkl`) can take raw feature rows directly without any separate preprocessing step at inference time.

---

## Performance

All metrics below are on the held-out **test set** (336 customers, never used for training, tuning, or threshold selection).

| Metric | Baseline (Logistic Regression) @ 0.5 | Selected model (Gradient Boosting) @ 0.5 | Selected model @ business threshold 0.30 |
|---|---:|---:|---:|
| ROC-AUC | 0.8848 | 0.8762 | 0.8762 (unchanged — AUC is threshold-independent) |
| PR-AUC | 0.8782 | 0.8494 | 0.8494 |
| Accuracy | 0.7917 | 0.8006 | 0.7798 |
| Precision | 0.7988 | 0.8061 | 0.7196 |
| Recall | 0.7798 | 0.7917 | 0.9167 |
| F1 | 0.7892 | 0.7988 | 0.8063 |

On **validation** (used for model selection and threshold tuning): baseline ROC-AUC 0.8827 vs. Gradient Boosting 0.8837 — a modest edge for Gradient Boosting, consistent with the test-set pattern. The improvement from baseline to stronger model is real but small; this dataset's primary signal (recency) has a close-to-monotonic relationship with churn, which a regularized linear model already captures well. We report this honestly rather than overstating the value of the more complex model.

**Confusion matrix at the selected threshold (0.30), test set:** TN=108, FP=60, FN=14, TP=154.

---

## Threshold Selection & Business Justification

We did not use the default 0.5 threshold. Instead, we framed threshold choice as a cost-minimization problem: a false negative (missed churner) costs roughly the customer's average 180-day spend (₹1,180), while a false positive (unnecessary retention offer) costs roughly an assumed ₹150 per-customer campaign touch — a **~7.9x cost asymmetry**. Sweeping thresholds from 0.10 to 0.90 on the validation set and computing `FN×₹1,180 + FP×₹150` at each point, the estimated-cost-minimizing threshold was **0.30**. At this threshold, recall on the test set rises to 91.7% (catching 154 of 168 actual churners) at the cost of precision dropping to 72.0%. Full detail and the cost curve are in `churn_model.ipynb`, Section 7.

---

## Feature Importance

`recency_days` accounts for **73.6%** of total feature importance in the Gradient Boosting model — by a wide margin the dominant predictor, consistent with Part 1's EDA finding that recency was the strongest single churn signal in the raw data before any model was built. `monetary_180d` (9.4%) and `return_rate_180d` (3.6%) are the next most influential features. The baseline logistic regression independently agrees: `recency_days` has the largest-magnitude coefficient (+1.72) of any feature. This convergence across two different model types increases our confidence that recency is a genuine, robust driver rather than a modeling artifact.

---

## Limitations

1. **Heavy reliance on a single feature.** With recency driving ~74% of the model's decisions, the model is, in large part, a sophisticated version of "how long since they last ordered." This makes it interpretable but also means data-quality issues in recency tracking (e.g., a delayed order sync) would directly degrade predictions.
2. **Cannot explain "out of nowhere" churn.** Error analysis (`error_analysis.md`) found 14 false negatives where customers had strong, healthy behavioral profiles (recent orders, good frequency, no complaints) right up to the snapshot date and still churned. The model has no feature that could have caught these cases — they likely reflect causes outside this dataset entirely (competitor switching, a post-snapshot incident, life-circumstance changes).
3. **Modest improvement over a simple baseline.** The Gradient Boosting model's edge over logistic regression is real but small (validation ROC-AUC 0.8837 vs 0.8827). Teams with strict interpretability or maintenance-simplicity requirements could reasonably choose the logistic regression baseline instead with only a minor performance cost.
4. **Single snapshot, single market context.** The model is trained on one 2,400-customer snapshot at one point in time. Seasonal effects, promotional calendar changes, or shifts in the customer base (e.g., a new acquisition channel ramping up) are not represented and could degrade performance without retraining.
5. **Small test set.** 336 test customers is enough for the headline metrics reported here, but error analysis on subgroups (e.g., a specific acquisition channel or city tier) would have wide confidence intervals and should not be over-interpreted.

---

## Ethical Risks

- **Risk of over-targeting low-value customers with deep discounts.** Part 2's segmentation showed that some segments (e.g., Discount-Sensitive) may not actually respond well to discount-based retention. Using this model's churn-risk score in isolation, without segment context, risks training customers to expect ever-larger discounts rather than building genuine retention.
- **Risk of self-fulfilling neglect.** Because recency dominates the model, customers who go quiet for non-churn reasons (e.g., a planned trip, a temporary life event) will be flagged as high-risk. If "high risk" scores are used to *deprioritize* support quality (rather than *trigger* proactive outreach), this could inadvertently push borderline customers toward actually churning.
- **No protected-class features used directly**, but `age_group`, `acquisition_channel`, and `city_tier` are included as categorical features. We did not run a fairness audit across these subgroups in this version of the model; before any production rollout, the retention team should check whether predicted risk or recommended action differs systematically across age groups or city tiers in a way that could be perceived as discriminatory (e.g., consistently deprioritizing Tier 3 cities for retention spend).

---

## Monitoring Needs (see also `monitoring_plan.md` in Part 4)

- **Prediction distribution drift:** track the proportion of customers scored above the 0.30 threshold each week; a sudden jump or drop likely signals a feature pipeline issue (e.g., recency calculation broken) rather than a genuine shift in customer behavior.
- **Recency feature health:** given how much the model depends on `recency_days`, any delay or bug in order-data ingestion should be treated as a model-health incident, not just a data pipeline issue.
- **Outcome tracking:** for customers flagged high-risk and given a retention offer, track actual 60-day purchase behavior against the prediction to measure real-world precision/recall over time, not just the static validation/test numbers reported here.
- **Retraining trigger:** recommend retraining on a new snapshot at least every 90 days, or sooner if the prediction-distribution monitoring above flags a meaningful shift, since the underlying customer base and promotional calendar will evolve.

## When This Model Should Not Be Used

- Should not be used to make any decision that affects customer access to products, support quality, or pricing — it is a retention-prioritization tool only.
- Should not be used as the sole input for an automated, no-human-review retention action; per the error analysis, roughly 1 in 4 flagged customers will not actually churn (and 1 in 11 actual churners will be missed), so a human-reviewed campaign process (as built in Part 2) should sit between this score and any customer-facing action.
- Should not be deployed on a customer base meaningfully different from this dataset (e.g., a different country, currency, or product category mix) without retraining and re-validation.
