"""Markdown reports built from real numbers (metrics.json + the churn definition).

They are written by Python, not by the LLM, so the numbers and the cutoff
documentation are always correct. Agents can add interpretation on top.
"""


def evaluation_report(metrics: dict, churn: dict) -> str:
    cm = metrics["confusion_matrix"]
    return f"""# Evaluation report

Model: **{metrics['model']}** (stage 1 baseline). Test set: {metrics['n_test']} customers
({metrics['churn_rate_test']:.1%} churners), train set: {metrics['n_train']} customers.
Split: stratified 80/20, `random_state={metrics['random_state']}`. Threshold: {metrics['threshold']}.

## Metrics (test set)

| Metric | Value |
|---|---|
| ROC-AUC | {metrics['roc_auc']:.3f} |
| F1 | {metrics['f1']:.3f} |
| Precision | {metrics['precision']:.3f} |
| Recall | {metrics['recall']:.3f} |
| Accuracy | {metrics['accuracy']:.3f} |

## Confusion matrix (test set)

| | Predicted stay (0) | Predicted churn (1) |
|---|---|---|
| **Actual stay (0)** | {cm['tn']} | {cm['fp']} |
| **Actual churn (1)** | {cm['fn']} | {cm['tp']} |

## How to read this

- **Precision**: of the customers flagged as churners, the share that really churned.
- **Recall**: of the customers who really churned, the share the model caught.
- A random guess has ROC-AUC 0.5. Always predicting "churn" would give accuracy
  {metrics['churn_rate_test']:.1%}.

Churn definition: cutoff {churn['cutoff_date']}, window {churn['window_days']} days
(until {churn['window_end']}). See `model_card.md`.
"""


def model_card(metrics: dict, churn: dict, n_customers: int, feature_columns: list[str]) -> str:
    features = "\n".join(f"- `{c}`" for c in feature_columns)
    return f"""# Model card: RetailPulse churn model

## Purpose
Predict which customers of a UK online gift store are likely to churn, so the
business can reach out to them before they leave. The output is a churn probability
per customer. It supports a human decision and is not an automatic action.

## Churn definition and cutoff
- **Cutoff date:** {churn['cutoff_date']}.
- **Features** use only transactions **before** the cutoff (no leakage from the future).
- **Label:** churn = 1 if the customer made **no purchase in the {churn['window_days']} days after
  the cutoff** (until {churn['window_end']}), otherwise 0.
- **Population:** only customers with at least one purchase before the cutoff.
- The cutoff is at least {churn['window_days']} days before the end of the data ({churn['data_end']}).

## Training data
Online Retail II (UCI 502), 12/2009 to 12/2011, cleaned (no missing Customer ID, no
cancellations, Quantity > 0, Price > 0, no duplicates). {n_customers} customers, of which
{metrics['churn_rate_train']:.1%} churn in the training split.

Features (per customer, computed before the cutoff):
{features}

## Model
{metrics['model']} with log1p and standard scaling. Stratified 80/20 split,
`random_state={metrics['random_state']}`.

## Metrics (test set, {metrics['n_test']} customers)
ROC-AUC {metrics['roc_auc']:.3f}, F1 {metrics['f1']:.3f}, precision {metrics['precision']:.3f},
recall {metrics['recall']:.3f}. Full details in `evaluation_report.md`.

## Limitations
- One fixed cutoff. Behaviour may differ in other seasons, so the model should be
  re-checked with other cutoffs.
- The 90-day window starts in September, so it includes the Christmas season, when
  even occasional customers tend to buy.
- Only purchase history is used: no demographics, marketing or web data.
- Many customers are wholesalers, whose buying rhythm differs from retail customers.
- Data is from 2009–2011 and from one store. It may not reflect current behaviour.

## Ethical considerations
- Customers are identified only by an ID, with no personal details.
- A churn score should lead to a helpful action, such as an offer or a check-in,
  not to worse treatment of the customer.
- Mistakes have a cost: a false alarm spends a discount unnecessarily, and a missed
  churner is a lost customer. The threshold should be chosen with the business.
"""
