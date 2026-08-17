# Power BI Dashboard Guide

Import the cleaned CSV and create a one-to-many relationship from `Date[Date]` to the transaction date. Mark the Date table as a date table.

## KPIs and DAX

```DAX
Transactions = COUNTROWS(Transactions)
Fraud Transactions = CALCULATE([Transactions], Transactions[is_fraud] = 1)
Fraud Rate = DIVIDE([Fraud Transactions], [Transactions], 0)
Total Amount = SUM(Transactions[transaction_amount])
Fraud Amount = CALCULATE([Total Amount], Transactions[is_fraud] = 1)
```

Use cards for Transactions, Fraud Rate, Fraud Amount, and Total Amount. Add slicers for date, merchant category, payment type, country and risk level. Use a line chart for daily fraud, clustered bars for fraud by category, a map for geography, and a decomposition tree for fraud amount drivers. Use navy `#0B1120`, blue `#2563EB`, green `#22C55E`, amber `#F59E0B`, and red `#EF4444`. Layout: KPI row, trend and category row, detail table and drill-through page.
