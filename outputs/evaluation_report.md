# Evaluation report

Model: **LogisticRegression** (stage 1 baseline). Test set: 1056 customers
(56.8% churners), train set: 4222 customers.
Split: stratified 80/20, `random_state=42`. Threshold: 0.5.

## Metrics (test set)

| Metric | Value |
|---|---|
| ROC-AUC | 0.790 |
| F1 | 0.781 |
| Precision | 0.741 |
| Recall | 0.825 |
| Accuracy | 0.737 |

## Confusion matrix (test set)

| | Predicted stay (0) | Predicted churn (1) |
|---|---|---|
| **Actual stay (0)** | 283 | 173 |
| **Actual churn (1)** | 105 | 495 |

## How to read this

- **Precision**: of the customers flagged as churners, the share that really churned.
- **Recall**: of the customers who really churned, the share the model caught.
- A random guess has ROC-AUC 0.5. Always predicting "churn" would give accuracy
  56.8%.

Churn definition: cutoff 2011-09-09, window 90 days
(until 2011-12-08). See `model_card.md`.
