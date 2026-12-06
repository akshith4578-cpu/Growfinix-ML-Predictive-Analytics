# Credit Card Fraud Detection Dataset

## Primary Public Dataset Reference
- **Dataset**: Credit Card Fraud Detection (ULB Machine Learning Group)
- **Kaggle URL**: `https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud`
- **OpenML ID**: `1597` (`creditcard`)
- **Schema**: `Time`, `V1`–`V28` (anonymized PCA components), `Amount`, `Class` (`0` = Legitimate, `1` = Fraud)

## Included Ready-to-Run Dataset (`creditcard_fraud_sample.csv`)
Because the full `creditcard.csv` file (~150 MB) exceeds GitHub's 100 MB file limit, this repository includes a lightweight, anonymized **30,000-transaction dataset** (`creditcard_fraud_sample.csv`) following the exact `Time, V1..V28, Amount, Class` schema with realistic severe class imbalance (~0.45% fraud rate, 135 fraudulent vs. 29,865 legitimate transactions) and **zero real financial or personal data**.

### Optional: Run on the Full Kaggle Dataset
If you download `creditcard.csv` from Kaggle and place it in this `dataset/` folder, `src/data_preprocessing.py` will automatically detect and use it.
