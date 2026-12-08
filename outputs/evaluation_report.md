# Evaluation report

**Selected model: LogisticRegression**. Rule: highest mean ROC-AUC in 5-fold CV on the training set; a difference below 0.01 is a tie, won by the simpler model.

RandomForest has the highest CV ROC-AUC, but LogisticRegression is within 0.01 of it (0.0006 lower), so it is a tie and the simpler model, LogisticRegression, is selected.

The test set was not used to choose the model, so its numbers are an honest estimate.

Data: 3459 customers for training, 865 for testing
(49.6% churners in the test set). Stratified 80/20 split,
`random_state=42`, threshold 0.5.

## Model comparison

| Model | CV ROC-AUC (train) | Test ROC-AUC | Test F1 | Test precision | Test recall | Test accuracy |
|---|---|---|---|---|---|---|
| LogisticRegression (selected) | 0.757 ± 0.018 | 0.761 | 0.694 | 0.690 | 0.699 | 0.695 |
| RandomForest | 0.757 ± 0.015 | 0.751 | 0.676 | 0.662 | 0.690 | 0.672 |

## Details per model (test set)

### LogisticRegression

| | Predicted stay (0) | Predicted churn (1) |
|---|---|---|
| **Actual stay (0)** | 301 | 135 |
| **Actual churn (1)** | 129 | 300 |

Feature importance (absolute coefficient, scaled features): `monetary` 0.722, `frequency` 0.446, `tenure_days` 0.335, `recency_days` 0.299, `avg_order_value` 0.202

### RandomForest

| | Predicted stay (0) | Predicted churn (1) |
|---|---|---|
| **Actual stay (0)** | 285 | 151 |
| **Actual churn (1)** | 133 | 296 |

Feature importance (impurity importance): `recency_days` 0.282, `monetary` 0.241, `tenure_days` 0.165, `frequency` 0.158, `avg_order_value` 0.154

## How to read this

- **ROC-AUC**: how well the model ranks churners above non-churners (0.5 = random, 1 = perfect).
- **Precision**: of the customers flagged as churners, the share that really churned.
- **Recall**: of the customers who really churned, the share the model caught.
- Always predicting "churn" would give accuracy 49.6%.

Churn definition: cutoff 2011-09-09, window 90 days
(until 2011-12-08), population active in the 365
days before the cutoff. See `model_card.md`.
