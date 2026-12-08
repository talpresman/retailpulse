# Business insights

## Data quality
The cleaning process resulted in the removal of a total of 287,946 rows from the dataset, leaving 779,425 valid entries. The main reasons for removal included:
- **Missing Customer ID**: 243,007 rows were eliminated due to the absence of a Customer ID.
- **Cancelled Invoices**: 18,744 rows were removed because they were identified as cancelled invoices (starting with 'C').
- **Price Issues**: 71 rows were removed for having a price less than or equal to zero.
- **Duplicate Entries**: 26,124 exact duplicate rows were also removed.

After cleaning, the dataset contains 5,878 unique customers and 36,969 invoices, with data spanning from December 1, 2009, to December 9, 2011.

## Revenue patterns
The analysis of monthly revenue reveals significant trends:
- **Peak Revenue**: November 2010 was the peak month, generating £1.2 million.
- **Seasonal Trends**: Revenue typically rises in the autumn months (September to November) in anticipation of the Christmas season. However, December 2011's revenue is partial and should not be interpreted as a definitive trend.
- **Monthly Revenue Overview**: 
  - December 2009: £683,504.01
  - November 2010: £1,166,460.02
  - December 2011 (partial): £517,208.44

## Customers and markets
The customer base is heavily concentrated:
- **Revenue Concentration**: The top 10% of customers contribute to 64% of total revenue, while the top 20% account for 77%.
- **Geographical Distribution**: The UK dominates the revenue landscape, accounting for 83% of total revenue. When excluding the UK, the top contributing countries include:
  - EIRE: £616,570.54
  - Netherlands: £554,038.09
  - Germany: £425,019.71
  - France: £348,768.96

## What this means for churn
Churn is defined based on a cutoff date of September 9, 2011, with a 90-day window leading up to December 8, 2011. Customers who have not made a purchase during this period are considered at risk of churning. 

Given the revenue concentration, particular attention should be directed towards the top customers, especially those in the top 20% who contribute significantly to revenue. Monitoring their purchasing behavior and engagement can help identify potential churn risks early, allowing for targeted retention strategies.