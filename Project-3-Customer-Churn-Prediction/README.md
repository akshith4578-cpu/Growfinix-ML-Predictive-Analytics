# Project 3: E-Commerce – Customer Churn Prediction

## Objective
Predict which subscription/app customers are at high risk of canceling (`Churn = 1`) based on contract details, tenure, billing behavior, and service adoption, using **Random Forest** and **XGBoost**.

## Dataset
- **Source**: IBM Sample Datasets (`Telco-Customer-Churn.csv`)
- **Size**: `7,043` customer records (`5,174` retained / `1,869` churned = `26.54%` churn rate)
- **Data Cleaning**: Coerced `TotalCharges` string blanks (`11` rows with `tenure == 0`) to numeric `0.0`, dropped `customerID`, and encoded `Churn` as binary (`0/1`).

## Feature Engineering
- `AvgMonthlySpend`: Historical average monthly spend (`TotalCharges / tenure`)
- `ChargeRatio`: Ratio of current `MonthlyCharges` to `AvgMonthlySpend` (captures recent price increases)
- `NumServices`: Total number of subscribed add-on services (`OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`)
- `IsAutoPay`: Binary flag for automatic payment methods
- `TenureGroup`: Binned tenure stage (`0-12m`, `13-24m`, `25-48m`, `49m+`)

## Tech Stack
- Python, Pandas, NumPy, Matplotlib, Seaborn
- Scikit-learn (`ColumnTransformer`, `OneHotEncoder`, `StandardScaler`, `RandomForestClassifier`)
- XGBoost (`XGBClassifier`)
- Joblib

## Evaluation Results (Test Set: 1,409 Customers)

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Random Forest (Balanced) | **0.7644** | **0.5386** | **0.7834** | **0.6383** | 0.8418 |
| **XGBoost (Weighted)** | 0.7502 | 0.5196 | 0.7781 | 0.6231 | **0.8420** |

- **Selected Model**: **XGBoost** (`ROC-AUC = 0.8420`, saved to `models/best_churn_model.joblib`); **Random Forest** achieved the highest F1-Score (`0.6383`) and Recall (`78.34%`).

## Why Customers Churn (Key Findings)
1. **Month-to-Month Contracts**: Highest predictor of churn (`Contract_Month-to-month` ranked #1 in both models) due to zero switching penalty.
2. **Low Tenure (0–12 Months)**: New customers who have not built product habits churn at dramatically higher rates than 2+ year customers.
3. **Lack of Protective Add-Ons**: Customers without `OnlineSecurity` and `TechSupport` churn significantly more frequently.
4. **Fiber Optic & Electronic Check Users**: Higher monthly bills combined with manual electronic-check billing correlate with elevated churn.

## Visualizations

| Behavioral Churn Patterns | Model Evaluation & ROC | Feature Importance |
| :---: | :---: | :---: |
| ![EDA Churn](results/eda_churn_patterns.png) | ![Model Eval](results/model_comparison_eval.png) | ![Feature Importance](results/feature_importance.png) |

## How to Run
```bash
cd Project-3-Customer-Churn-Prediction
python src/train_and_evaluate.py
```
Or open and execute `notebook.ipynb`.
