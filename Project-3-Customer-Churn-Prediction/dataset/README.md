# Customer Churn Dataset (IBM Telco Customer Churn)

- **Source**: IBM Sample Datasets (`Telco-Customer-Churn.csv`)
- **URL**: `https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv`
- **Records**: 7,043 anonymized subscription customer records across 21 columns
- **Target Variable**: `Churn` (`Yes` -> `1`, `No` -> `0`), representing whether a customer canceled their subscription in the last month.

## Data Cleaning Notes
- `TotalCharges` contains 11 blank whitespace strings (`" "`) for brand-new customers (`tenure == 0`), which are coerced to `NaN` and imputed (`0.0` or `MonthlyCharges` / median) cleanly.
- `customerID` is a unique identifier and is dropped prior to modeling.
