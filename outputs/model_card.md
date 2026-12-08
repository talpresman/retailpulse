# Model card: RetailPulse churn model

## Purpose
Predict which active customers of a UK online gift store are likely to churn, so the
business can reach out to them before they leave. The output is a churn probability
per customer. It supports a human decision and is not an automatic action.

## Churn definition and cutoff
- **Cutoff date:** 2011-09-09.
- **Features** use only transactions **before** the cutoff (no leakage from the future).
- **Label:** churn = 1 if the customer made **no purchase in the 90 days after
  the cutoff** (until 2011-12-08), otherwise 0.
- **Population:** only customers with at least one purchase in the
  **365 days before the cutoff** (from 2010-09-09).
  Customers who stopped buying earlier have already left, so they are not "at risk".
- The cutoff is at least 90 days before the end of the data (2011-12-09).

## Training data
Online Retail II (UCI 502), 12/2009 to 12/2011, cleaned (no missing Customer ID, no
cancellations, Quantity > 0, Price > 0, no duplicates). 4324 active customers,
of which 49.6% churn in the training split.

Features (per customer, computed from all purchases before the cutoff):
- `recency_days`
- `frequency`
- `monetary`
- `tenure_days`
- `avg_order_value`

## Model
**LogisticRegression**, chosen by this rule: highest mean ROC-AUC in 5-fold CV on the training set; a difference below 0.01 is a tie, won by the simpler model.
RandomForest has the highest CV ROC-AUC, but LogisticRegression is within 0.01 of it (0.0006 lower), so it is a tie and the simpler model, LogisticRegression, is selected.
Also compared: RandomForest (CV ROC-AUC 0.757, test 0.751).
Stratified 80/20 split, `random_state=42`.
Most important features: `monetary`, `frequency`, `tenure_days`.

## Metrics (test set, 865 customers)
ROC-AUC 0.761, F1 0.694, precision 0.690,
recall 0.699. CV ROC-AUC on the training set: 0.757
± 0.018. Full comparison in `evaluation_report.md`.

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
