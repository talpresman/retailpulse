# Business insights

## Data quality
The data cleaning process resulted in a significant reduction of the dataset, with a total of 287,946 rows removed from the original 1,067,371. The cleaning steps included:
- **Missing Customer ID**: 243,007 rows were removed due to missing customer identifiers.
- **Cancelled invoices**: 18,744 rows were eliminated as they were marked with a 'C' indicating cancellation.
- **Price issues**: 71 rows were removed due to prices being less than or equal to zero.
- **Exact duplicates**: 26,124 duplicate rows were identified and removed.

After cleaning, the dataset contains 779,425 rows, representing 5,878 unique customers and 36,969 invoices, with data spanning from December 1, 2009, to December 9, 2011.

## Revenue patterns
The analysis of monthly revenue reveals a clear trend and seasonality:
- The peak revenue month was **November 2010**, with total revenue reaching **£1.2 million**.
- Revenue typically increases during the autumn months (September to November) in anticipation of the Christmas season.
- The last month of data (December 2011) is partial, and the observed drop in revenue should not be interpreted as a declining trend.

Monthly revenue figures show fluctuations, with notable highs and lows:
- December 2009: £683,504.01
- November 2010: £1,166,460.02
- December 2011 (partial): £517,208.44

## Customers and markets
The customer base is concentrated primarily in the UK, which accounts for **83%** of total revenue. The top 10% of customers contribute to **64%** of the total revenue, while the top 20% account for **77%**. 

When excluding the UK, the following countries emerge as significant contributors:
- **EIRE**: £616,570.54
- **Netherlands**: £554,038.09
- **Germany**: £425,019.71
- **France**: £348,768.96
- **Australia**: £169,283.46

This indicates a strong reliance on the UK market, with other countries contributing less significantly.

## What this means for churn
Churn is defined as a customer who was active in the 365 days before the cutoff date (September 9, 2011) but made no purchases in the 90 days following that date (up to December 8, 2011). 

Given the concentration of revenue among a small percentage of customers, it is crucial to monitor the purchasing behavior of these key accounts closely. Customers who have not made purchases in the last 90 days should be flagged for potential churn risk. 

The data suggests that proactive engagement strategies should be implemented for these customers to encourage repeat purchases and mitigate churn. Special attention should be given to the top customers, as their loss could significantly impact overall revenue.