# LinkedIn Video Script – Project 3: E-Commerce – Customer Churn Prediction

- **Target Length:** 75 seconds (60–90s)
- **Video Title:** Predicting Customer Churn with Random Forest & XGBoost | Growfinix ML Internship (Project 3)
- **Video Description:** End-to-end subscription churn prediction on 7,043 IBM Telco records with domain feature engineering (`AvgMonthlySpend`, `ChargeRatio`, `NumServices`, `IsAutoPay`, `TenureGroup`), comparing class-weighted Random Forest and XGBoost.
- **Visual Theme:** Dark SaaS analytics theme (`#111827`), emerald (`#2A9D8F`) & amber-orange (`#E76F51`), clean feature-importance bars.
- **Copyright-Safe Music Suggestions:**
  - *YouTube Audio Library*: "Data Stream" / "Upbeat Tech Presentation"
  - *Pixabay Music*: "Modern SaaS Corporate" (Royalty-Free)

---

## Scene-by-Scene Storyboard & Narration Script

| Time | Scene | Visual / Screen Recording | Text Overlay | Narration Script |
| :--- | :--- | :--- | :--- | :--- |
| **0:00–0:08** | **Title & Hook** | Title card + metric: `Acquiring a new customer costs 5x more than retention` | `Project 3: Customer Churn Prediction` / `E-Commerce & SaaS Analytics` | "Acquiring a new user is far more expensive than keeping an existing one. For Project 3 of my Growfinix ML Internship, I built a churn predictor to spot at-risk subscribers early." |
| **0:08–0:22** | **Dataset & EDA** | Show `eda_churn_patterns.png` (Contract type, TenureGroup, PaymentMethod, MonthlyCharges) | `7,043 Customers • 26.54% Churn` / `Month-to-Month = Highest Risk` | "Analyzing 7,043 customer records from the IBM Telco dataset revealed clear behavioral triggers: month-to-month contracts, first-year tenure, electronic checks, and higher monthly bills dramatically elevate churn." |
| **0:22–0:36** | **Feature Engineering & Models** | Show `data_preprocessing.py` engineered features + `RandomForestClassifier` & `XGBClassifier` | `Engineered: ChargeRatio, NumServices` / `Random Forest vs. XGBoost` | "After cleaning blank `TotalCharges` entries, I engineered domain features like `AvgMonthlySpend`, `ChargeRatio`, `NumServices`, and `IsAutoPay`, then trained class-weighted Random Forest and XGBoost pipelines." |
| **0:36–0:58** | **Results & Churn Drivers** | Zoom into `model_comparison_eval.png` & `feature_importance.png` | `XGBoost: 0.8420 ROC-AUC` / `Random Forest: 0.6383 F1 | 78.34% Recall` | "On the 1,409-customer test set, XGBoost reached 0.8420 ROC-AUC while Random Forest delivered 78.34% recall and a 0.6383 F1-score. Feature importance confirmed that month-to-month contracts, fiber optic plans, and missing tech support or online security drive cancellations." |
| **0:58–1:15** | **Outcome & Closing** | Show `best_churn_model.joblib` + Growfinix Closing Screen | `Growfinix ML Internship • Month 1` / `github.com/akshith4578-cpu` | "Retention teams can use these risk scores to offer targeted annual discounts and security add-ons before users cancel. Check out the full repository on GitHub!" |

---

## Recording & Editing Instructions (OBS Studio + CapCut)
1. **OBS Studio**: Record `Project-3-Customer-Churn-Prediction/notebook.ipynb` running end-to-end plus `results/eda_churn_patterns.png` and `results/feature_importance.png`.
2. **CapCut**: Add callouts on `Contract_Month-to-month` and `0.8420 ROC-AUC`, keep background audio at `-20 dB`, export `1080p MP4`.

---

## LinkedIn Post Caption

```text
📉 Project 3/5 Complete — Customer Churn Prediction with Random Forest & XGBoost (Growfinix ML Internship)

Why do subscription users cancel—and how can ML predict it before they leave?

For Project 3 of my Month 1 ML Internship at Growfinix, I analyzed 7,043 customer records (`26.54%` churn rate) to build an actionable churn prediction pipeline:

🔹 Data Cleaning & Feature Engineering: Fixed blank `TotalCharges` records and engineered `AvgMonthlySpend`, `ChargeRatio`, `NumServices`, `IsAutoPay`, and `TenureGroup`.
🔹 Behavioral EDA: Discovered high churn concentration among Month-to-Month contracts, 0–12 month new users, Electronic Check payers, and subscribers without TechSupport/OnlineSecurity.
🔹 Modeling: Compared class-balanced Random Forest vs. scale-weighted XGBoost.

📊 Verified Test Results (1,409 Customers):
• Random Forest: 76.44% Accuracy | 78.34% Recall | 0.6383 F1 | 0.8418 ROC-AUC
• XGBoost: 75.02% Accuracy | 77.81% Recall | 0.6231 F1 | 0.8420 ROC-AUC

🔗 Explore the full notebook & code on GitHub:
https://github.com/akshith4578-cpu/Growfinix-ML-Predictive-Analytics

#CustomerChurn #XGBoost #RandomForest #MachineLearning #DataScience #EcommerceAnalytics #Growfinix #Python
```
