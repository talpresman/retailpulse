"""Markdown reports built from real numbers (metrics.json + the churn definition).

They are written by Python, not by the LLM, so the numbers and the cutoff
documentation are always correct. Agents can add interpretation on top.
"""


def _cm_table(cm: dict) -> str:
    return f"""| | Predicted stay (0) | Predicted churn (1) |
|---|---|---|
| **Actual stay (0)** | {cm['tn']} | {cm['fp']} |
| **Actual churn (1)** | {cm['fn']} | {cm['tp']} |"""


def evaluation_report(results: dict, churn: dict) -> str:
    models = results["models"]
    best = results["best_model"]
    rows = "\n".join(
        f"| {name}{' (selected)' if name == best else ''} | "
        f"{m['cv_roc_auc_mean']:.3f} ± {m['cv_roc_auc_std']:.3f} | {m['test']['roc_auc']:.3f} | "
        f"{m['test']['f1']:.3f} | {m['test']['precision']:.3f} | {m['test']['recall']:.3f} | "
        f"{m['test']['accuracy']:.3f} |"
        for name, m in models.items()
    )
    details = "\n\n".join(
        f"### {name}\n\n{_cm_table(m['test']['confusion_matrix'])}\n\n"
        "Feature importance (" + ("absolute coefficient, scaled features" if name == "LogisticRegression"
                                  else "impurity importance") + "): "
        + ", ".join(f"`{k}` {v:.3f}" for k, v in m["feature_importance"].items())
        for name, m in models.items()
    )
    return f"""# Evaluation report

**Selected model: {best}**. Rule: {results['selection_rule']}.

{results['selection_note']}

The test set was not used to choose the model, so its numbers are an honest estimate.

Data: {results['n_train']} customers for training, {results['n_test']} for testing
({results['churn_rate_test']:.1%} churners in the test set). Stratified 80/20 split,
`random_state={results['random_state']}`, threshold {results['threshold']}.

## Model comparison

| Model | CV ROC-AUC (train) | Test ROC-AUC | Test F1 | Test precision | Test recall | Test accuracy |
|---|---|---|---|---|---|---|
{rows}

## Details per model (test set)

{details}

## How to read this

- **ROC-AUC**: how well the model ranks churners above non-churners (0.5 = random, 1 = perfect).
- **Precision**: of the customers flagged as churners, the share that really churned.
- **Recall**: of the customers who really churned, the share the model caught.
- Always predicting "churn" would give accuracy {results['churn_rate_test']:.1%}.

Churn definition: cutoff {churn['cutoff_date']}, window {churn['window_days']} days
(until {churn['window_end']}), population active in the {churn['active_lookback_days']}
days before the cutoff. See `model_card.md`.
"""


def model_card(results: dict, churn: dict, n_customers: int, feature_columns: list[str]) -> str:
    best = results["best_model"]
    m = results["models"][best]
    t = m["test"]
    others = ", ".join(
        f"{name} (CV ROC-AUC {o['cv_roc_auc_mean']:.3f}, test {o['test']['roc_auc']:.3f})"
        for name, o in results["models"].items() if name != best
    )
    features = "\n".join(f"- `{c}`" for c in feature_columns)
    top = ", ".join(f"`{k}`" for k in list(m["feature_importance"])[:3])
    return f"""# Model card: RetailPulse churn model

## Purpose
Predict which active customers of a UK online gift store are likely to churn, so the
business can reach out to them before they leave. The output is a churn probability
per customer. It supports a human decision and is not an automatic action.

## Churn definition and cutoff
- **Cutoff date:** {churn['cutoff_date']}.
- **Features** use only transactions **before** the cutoff (no leakage from the future).
- **Label:** churn = 1 if the customer made **no purchase in the {churn['window_days']} days after
  the cutoff** (until {churn['window_end']}), otherwise 0.
- **Population:** only customers with at least one purchase in the
  **{churn['active_lookback_days']} days before the cutoff** (from {churn['active_from']}).
  Customers who stopped buying earlier have already left, so they are not "at risk".
- The cutoff is at least {churn['window_days']} days before the end of the data ({churn['data_end']}).

## Training data
Online Retail II (UCI 502), 12/2009 to 12/2011, cleaned (no missing Customer ID, no
cancellations, Quantity > 0, Price > 0, no duplicates). {n_customers} active customers,
of which {results['churn_rate_train']:.1%} churn in the training split.

Features (per customer, computed from all purchases before the cutoff):
{features}

## Model
**{best}**, chosen by this rule: {results['selection_rule']}.
{results['selection_note']}
Also compared: {others}.
Stratified 80/20 split, `random_state={results['random_state']}`.
Most important features: {top}.

## Metrics (test set, {results['n_test']} customers)
ROC-AUC {t['roc_auc']:.3f}, F1 {t['f1']:.3f}, precision {t['precision']:.3f},
recall {t['recall']:.3f}. CV ROC-AUC on the training set: {m['cv_roc_auc_mean']:.3f}
± {m['cv_roc_auc_std']:.3f}. Full comparison in `evaluation_report.md`.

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
