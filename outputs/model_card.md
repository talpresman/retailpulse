# Model card: RetailPulse churn model

## Purpose
Predict which customers of a UK online gift store are likely to churn, so the
business can reach out to them before they leave. The output is a churn probability
per customer. It supports a human decision and is not an automatic action.

## Churn definition and cutoff
- **Cutoff date:** 2011-09-09.
- **Features** use only transactions **before** the cutoff (no leakage from the future).
- **Label:** churn = 1 if the customer made **no purchase in the 90 days after
  the cutoff** (until 2011-12-08), otherwise 0.
- **Population:** only customers with at least one purchase before the cutoff.
- The cutoff is at least 90 days before the end of the data (2011-12-09).

## Training data
Online Retail II (UCI 502), 12/2009 to 12/2011, cleaned (no missing Customer ID, no
cancellations, Quantity > 0, Price > 0, no duplicates). 5278 customers, of which
56.8% churn in the training split.

Features (per customer, computed before the cutoff):
- `recency_days`
- `frequency`
- `monetary`
- `tenure_days`
- `avg_order_value`

## Model
LogisticRegression with log1p and standard scaling. Stratified 80/20 split,
`random_state=42`.

## Metrics (test set, 1056 customers)
ROC-AUC 0.790, F1 0.781, precision 0.741,
recall 0.825. Full details in `evaluation_report.md`.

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
