# Error Analysis — D2C Churn Capstone (Part 3)

**Model:** Gradient Boosting (tuned), threshold = 0.30
**Evaluated on:** held-out test set (336 customers, never used in training or threshold selection)
**Result at this threshold:** Precision 0.7196, Recall 0.9167, F1 0.8063 — 154 true positives, 14 false negatives, 60 false positives, 108 true negatives.

This document interprets the false positives and false negatives with specific customer examples, and what each error type means for the business.

---

## False Negatives (14 customers) — Model said "retain," customer actually churned

**This is the costlier error type.** A false negative means a customer who needed a retention offer never received one, because the model judged them low-risk. Given the ~7.9x cost asymmetry used in threshold selection (average customer value vs. campaign cost), every false negative here represents real revenue that wasn't protected.

| customer_id | churn_proba | recency_days | frequency_180d | monetary_180d | tickets (90d) | sessions (30d) |
|---|---:|---:|---:|---:|---:|---:|
| CUST00184 | 0.047 | 14 | 3 | ₹2,456.91 | 0 | 6 |
| CUST01990 | 0.079 | 59 | 4 | ₹3,877.77 | 0 | 11 |
| CUST01655 | 0.090 | 13 | 2 | ₹1,358.99 | 0 | 2 |
| CUST02072 | 0.112 | 35 | 7 | ₹4,340.19 | 0 | 4 |
| CUST01303 | 0.122 | 20 | 1 | ₹844.74 | 1 | 3 |
| CUST00838 | 0.124 | 9 | 1 | ₹402.67 | 1 | 11 |
| CUST00592 | 0.126 | 20 | 1 | ₹627.36 | 0 | 3 |
| CUST02298 | 0.190 | 100 | 3 | ₹2,204.46 | 0 | 13 |
| CUST00866 | 0.196 | 26 | 1 | ₹1,280.71 | 0 | 5 |
| CUST01253 | 0.203 | 99 | 2 | ₹2,035.62 | 0 | 13 |
| CUST02060 | 0.230 | 23 | 2 | ₹1,331.01 | 2 | 4 |
| CUST01617 | 0.240 | 71 | 2 | ₹1,632.85 | 1 | 9 |
| CUST01826 | 0.243 | 57 | 3 | ₹1,929.30 | 0 | 0 |
| CUST00938 | 0.262 | 26 | 1 | ₹1,882.40 | 1 | 1 |

**What we found:** the most striking pattern is that several of the model's most confident misses (`CUST00184`, `CUST01990`, `CUST01655`, `CUST02072`) have *excellent* behavioral profiles by every measure we have — recency under 60 days, healthy order frequency, strong spend, and no support complaints. `CUST02072` in particular had 7 orders in 180 days (among the highest in the entire test set) and still churned. These customers don't fit the "slow fade" pattern that drives most of the model's predictive power (recency dominates feature importance at 73.6%, per the notebook). This points to a real limitation: **some churn in this dataset appears to be triggered by something the model can't see** — a single bad post-snapshot experience, a competitor offer, or a life-circumstance change that wouldn't show up as degraded recency/frequency/ticket signals before the snapshot date.

**Business implication:** a pure behavioral-recency model will systematically under-flag the customers who churn "out of nowhere." If the company wants to catch this group, it would need either (a) a faster-refreshing snapshot cadence so a single missed order shows up sooner, or (b) qualitative signals not present in this dataset (e.g., a recent price-comparison visit elsewhere, a competitor promotion timeline). We recommend treating the 91.7% recall figure as a ceiling given current features, not a number that more model tuning alone will meaningfully improve.

---

## False Positives (60 customers) — Model said "churn," customer actually retained

**This is the cheaper error type** under our cost framing, but still represents wasted campaign spend (≈₹150/customer × 60 = ₹9,000 on this test set alone, scaled to the full customer base this could be a meaningful line item).

Top 6 most confident false positives:

| customer_id | churn_proba | recency_days | frequency_180d | monetary_180d | return_rate_180d | sessions (30d) |
|---|---:|---:|---:|---:|---:|---:|
| CUST01017 | 0.934 | 133 | 2 | ₹1,167.28 | 0.50 | 3 |
| CUST01614 | 0.922 | 103 | 2 | ₹1,352.11 | 0.50 | 4 |
| CUST01246 | 0.919 | 262 | 0 | ₹0.00 | 0.00 | 1 |
| CUST00437 | 0.912 | 151 | 1 | ₹729.22 | 0.00 | 0 |
| CUST01325 | 0.898 | 186 | 0 | ₹0.00 | 0.00 | 1 |
| CUST01405 | 0.881 | 140 | 1 | ₹1,013.03 | 0.00 | 2 |

**What we found:** these are customers the model is reacting to almost entirely on long recency (103-262 days) and low/zero frequency — exactly the pattern that correctly predicts churn for the majority of similar customers (Part 1 showed 91-180+ day recency carries 79-91% churn rates in the broader dataset). `CUST01246` and `CUST01325` had literally zero orders and zero monetary value in the 180-day window, which is about as strong a "should churn" signal as the feature set can produce — yet they returned anyway. There's no clear secondary signal (no high ticket count, no unusual web activity spike) that would have warned the model these specific customers were exceptions.

**Business implication:** false positives at this threshold are concentrated among genuinely high-recency, low-frequency customers — the model isn't making arbitrary mistakes, it's making the statistically correct call on customers who happened to be in the minority outcome for their risk profile. Since the recommended action for flagged customers (per Part 2's retention strategy) is a moderate-cost offer rather than an aggressive, costly intervention, this error type is an acceptable trade-off given the chosen threshold.

---

## Summary

- False negatives (14) are the higher-risk error type and are concentrated among customers with otherwise-healthy behavioral profiles, suggesting a feature-coverage gap rather than a tunable model weakness.
- False positives (60) are concentrated among customers with genuinely poor recency/frequency profiles who simply landed on the "retained" side of a real probability, not a model blind spot.
- Given the 7.9x cost asymmetry used for threshold selection, accepting more false positives (60) to minimize false negatives (14) is the correct trade-off, and this is reflected in the chosen 0.30 threshold.
