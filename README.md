# Growfinix-ML-Predictive-Analytics

**Month 1: Classic ML & Predictive Analytics (Basic to Mid-Level)**  
**Intern:** Akshith J (2nd-Year B.E./B.Tech Computer Science Engineering Student)  
**Organization:** Growfinix – Machine Learning Internship  
**GitHub:** [akshith4578-cpu/Growfinix-ML-Predictive-Analytics](https://github.com/akshith4578-cpu/Growfinix-ML-Predictive-Analytics)

---

## Repository Overview

This repository brings together **five end-to-end Classic Machine Learning & Predictive Analytics projects** spanning **Healthcare, Finance, E-Commerce, Retail, and Energy**. Every project includes clean modular Python source code, reproducible datasets, executed Jupyter notebooks, leak-free scikit-learn/XGBoost/Statsmodels pipelines, evaluation metrics, publication-quality visualizations, saved models, and LinkedIn demonstration video resources.

### Recommended GitHub Topics
`machine-learning` `predictive-analytics` `python` `scikit-learn` `xgboost` `imbalanced-data` `smote` `isolation-forest` `market-basket-analysis` `apriori` `time-series-forecasting` `arima` `sarima` `data-science` `growfinix`

---

## Portfolio Summary & Verified Results

| # | Domain & Project | Core Algorithms | Dataset Size | Key Verified Results |
| :-: | :--- | :--- | :--- | :--- |
| 1 | **[Healthcare – Heart Disease Prediction](Project-1-Heart-Disease-Prediction/README.md)** | Logistic Regression, SVM (RBF) | 303 patients (UCI Cleveland) | **86.89% Acc**, **92.86% Recall**, **0.9513 ROC-AUC** (LogReg) |
| 2 | **[Finance – Credit Card Fraud Detection](Project-2-Credit-Card-Fraud-Detection/README.md)** | Isolation Forest, SMOTE + LogReg, SMOTE + Random Forest | 30,000 txns (0.45% fraud) | **0.9480 PR-AUC** (LogReg+SMOTE), **0.9259 F1** (RF+SMOTE) |
| 3 | **[E-Commerce – Customer Churn Prediction](Project-3-Customer-Churn-Prediction/README.md)** | Random Forest, XGBoost | 7,043 customers (IBM Telco) | **0.8420 ROC-AUC** (XGBoost), **0.6383 F1 / 78.34% Recall** (RF) |
| 4 | **[Retail – Market Basket Analysis](Project-4-Market-Basket-Analysis/README.md)** | Apriori, Association Rules | 9,835 baskets, 169 items | **333 Frequent Itemsets**, **168 Rules**, Top Lift **3.2950** |
| 5 | **[Energy – Power Consumption Forecasting](Project-5-Power-Consumption-Forecasting/README.md)** | ARIMA, Seasonal ARIMA (SARIMA) | 1,826 days (5 yrs OPSD) | **109.46 GWh MAE**, **8.74% MAPE** (36.1% MAE drop vs ARIMA) |

---

## Project Breakdown & Visual Previews

### 1. Healthcare – Heart Disease Prediction (Classification)
- **Objective**: Predict heart disease risk from anonymized patient metrics (`age`, `cp`, `trestbps`, `chol`, `thalach`, `oldpeak`, `ca`, `thal`) while mastering missing-value handling and feature scaling.
- **Methodology**: Cleaned `?` missing entries (`ca=4`, `thal=2`), built leak-free pipelines (`SimpleImputer` + `StandardScaler`), and compared **Logistic Regression** vs. **Calibrated RBF SVM**.
- **Outcome**: Logistic Regression reached **86.89% accuracy**, **92.86% recall**, and **0.9513 ROC-AUC**; `ca`, `thal`, `sex`, and `cp` emerged as top risk drivers.
- **Disclaimer**: *Strictly an educational ML model, not a medical diagnostic tool.*

![Project 1 Model Comparison](Project-1-Heart-Disease-Prediction/results/model_comparison_eval.png)

---

### 2. Finance – Credit Card Fraud Detection (Imbalanced Data)
- **Objective**: Detect rare fraudulent transactions (`0.45%` prevalence) where naive accuracy (`99.55%`) hides complete failure to catch fraud.
- **Methodology**: Scaled `Time` and `Amount` with `RobustScaler`, applied **Isolation Forest** for unsupervised anomaly scoring, and applied **SMOTE strictly inside `imblearn.pipeline.Pipeline`** during training.
- **Outcome**: **LogReg + SMOTE** achieved the top **PR-AUC (`0.9480`)** and raised fraud recall to `92.59%`, while **Random Forest + SMOTE** delivered the highest **F1-Score (`0.9259`)** (`25/27` frauds caught, only `2` false alarms).

![Project 2 Precision-Recall and Confusion Matrices](Project-2-Credit-Card-Fraud-Detection/results/model_comparison_pr_cm.png)

---

### 3. E-Commerce – Customer Churn Prediction
- **Objective**: Identify subscription customers likely to cancel so retention teams can intervene proactively.
- **Methodology**: Fixed `11` blank `TotalCharges` rows, engineered `AvgMonthlySpend`, `ChargeRatio`, `NumServices`, `IsAutoPay`, and `TenureGroup`, and compared class-weighted **Random Forest** and **XGBoost**.
- **Outcome**: **XGBoost** achieved **0.8420 ROC-AUC** while **Random Forest** led in **F1-Score (`0.6383`)** and **Recall (`78.34%`)**. Key churn drivers: `Contract_Month-to-month`, `Fiber optic`, lack of `OnlineSecurity`/`TechSupport`, and early `tenure`.

![Project 3 Churn Feature Importance](Project-3-Customer-Churn-Prediction/results/feature_importance.png)

---

### 4. Retail – Market Basket Analysis (Association Rules)
- **Objective**: Uncover co-purchased grocery items to power product recommendations, promotions, and shelf placement.
- **Methodology**: Cleaned `9,835` retail baskets, encoded them with `TransactionEncoder`, mined frequent itemsets via **Apriori** (`min_support = 0.01`), and filtered association rules (`lift >= 1.2`, `confidence >= 0.25`).
- **Outcome**: Discovered **333 frequent itemsets** and **168 association rules**, led by `citrus fruit, other vegetables -> root vegetables` (**Lift = 3.2950**) and `curd, whole milk -> yogurt` (**Confidence = 38.52%**, **Lift = 2.7614**).

![Project 4 Association Rules](Project-4-Market-Basket-Analysis/results/association_rules_visualization.png)

---

### 5. Energy – Power Consumption Forecasting (Time Series)
- **Objective**: Analyze 5 years of daily German electricity demand (`2013–2017`) and forecast the upcoming 30 days.
- **Methodology**: Enforced continuous daily frequency (`D`), verified stationarity (`ADF p = 0.0003`), decomposed trend/seasonality, split chronologically (`1,796` train / `30` test days), and compared **ARIMA(2,1,2)** against **SARIMA(1,1,1)x(1,1,1,7)**.
- **Outcome**: Modeling weekly seasonality (`s=7`) cut **MAE by 36.1%** (`171.28` -> `109.46` GWh) and **MAPE from 12.81% to 8.74%**, generating a 30-day forward forecast (`mean = 1,310.92 GWh/day`) with 95% confidence intervals.

![Project 5 Actual vs Predicted and Forecast](Project-5-Power-Consumption-Forecasting/results/actual_vs_predicted_and_forecast.png)

---

## Repository Structure

```text
Growfinix-ML-Predictive-Analytics/
├── README.md
├── requirements.txt
├── .gitignore
├── Project-1-Heart-Disease-Prediction/
│   ├── notebook.ipynb
│   ├── dataset/
│   ├── src/
│   ├── models/
│   ├── results/
│   └── README.md
├── Project-2-Credit-Card-Fraud-Detection/
│   ├── notebook.ipynb
│   ├── dataset/
│   ├── src/
│   ├── models/
│   ├── results/
│   └── README.md
├── Project-3-Customer-Churn-Prediction/
│   ├── notebook.ipynb
│   ├── dataset/
│   ├── src/
│   ├── models/
│   ├── results/
│   └── README.md
├── Project-4-Market-Basket-Analysis/
│   ├── notebook.ipynb
│   ├── dataset/
│   ├── src/
│   ├── results/
│   └── README.md
├── Project-5-Power-Consumption-Forecasting/
│   ├── notebook.ipynb
│   ├── dataset/
│   ├── src/
│   ├── models/
│   ├── results/
│   └── README.md
└── LinkedIn-Video-Resources/
    ├── Project-1-Video-Script.md
    ├── Project-1-Heart-Disease-Demo.mp4
    ├── Project-2-Video-Script.md
    ├── Project-2-Fraud-Detection-Demo.mp4
    ├── Project-3-Video-Script.md
    ├── Project-3-Customer-Churn-Demo.mp4
    ├── Project-4-Video-Script.md
    ├── Project-4-Market-Basket-Demo.mp4
    ├── Project-5-Video-Script.md
    └── Project-5-Power-Forecasting-Demo.mp4
```

---

## Installation & Execution

```bash
# 1. Clone the repository
git clone https://github.com/akshith4578-cpu/Growfinix-ML-Predictive-Analytics.git
cd Growfinix-ML-Predictive-Analytics

# 2. Create and activate a virtual environment (recommended)
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run any project end-to-end via Python scripts
python Project-1-Heart-Disease-Prediction/src/train_and_evaluate.py
python Project-2-Credit-Card-Fraud-Detection/src/train_and_evaluate.py
python Project-3-Customer-Churn-Prediction/src/train_and_evaluate.py
python Project-4-Market-Basket-Analysis/src/market_basket_analysis.py
python Project-5-Power-Consumption-Forecasting/src/train_and_forecast.py

# 5. Or launch Jupyter Notebook to explore interactively
jupyter notebook
```

---

## Author & Internship Acknowledgment
Built by **Akshith J** (2nd-Year Computer Science Engineering Student) during the **Growfinix Machine Learning Internship (Month 1)**.
