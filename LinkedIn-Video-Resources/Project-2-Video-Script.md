# LinkedIn Video Script – Project 2: Finance – Credit Card Fraud Detection (Imbalanced Data)

- **Target Length:** 75 seconds (60–90s)
- **Video Title:** Credit Card Fraud Detection with Isolation Forest & SMOTE | Growfinix ML Internship (Project 2)
- **Video Description:** Tackling severe class imbalance (0.45% fraud across 30,000 anonymized PCA transactions) using Isolation Forest, SMOTE inside `imblearn.pipeline.Pipeline`, Logistic Regression, and Random Forest, evaluated via Precision, Recall, F1-Score, and PR-AUC.
- **Visual Theme:** Dark fintech theme (`#0B132B`), emerald (`#2A9D8F`) & alert crimson (`#E63946`), clean PR-curve overlays.
- **Copyright-Safe Music Suggestions:**
  - *YouTube Audio Library*: "Cybernetic Pulse" / "Corporate Focus"
  - *Pixabay Music*: "Digital Security Beat" (Royalty-Free)

---

## Scene-by-Scene Storyboard & Narration Script

| Time | Scene | Visual / Screen Recording | Text Overlay | Narration Script |
| :--- | :--- | :--- | :--- | :--- |
| **0:00–0:09** | **Title & Hook** | Title card + animated stat: `99.55% Accuracy != Good Model` | `Project 2: Credit Card Fraud Detection` / `Imbalanced Data & SMOTE` | "If a fraud model gets 99.55% accuracy, is it production-ready? Not if 99.55% of transactions are legitimate! Here is how I solved extreme class imbalance for Project 2 at Growfinix." |
| **0:09–0:22** | **The Accuracy Paradox** | Show `eda_class_imbalance_and_distributions.png` (log-scale class bar + `LogAmount` + `V14`) | `30,000 Transactions | 0.45% Fraud` / `Accuracy Paradox Explained` | "In this 30,000-transaction anonymized PCA dataset, only 135 cases—0.45%—are fraudulent. A dummy model predicting zero fraud scores 99.55% accuracy while missing every single thief. That's why we evaluate Precision, Recall, F1, and PR-AUC." |
| **0:22–0:38** | **Workflow & Leak-Free SMOTE** | Show `train_and_evaluate.py`: `RobustScaler`, `IsolationForest`, and `ImbPipeline([('prep', ...), ('smote', SMOTE()), ('clf', ...)])` | `Isolation Forest (Unsupervised)` / `SMOTE on Train Only (Zero Leakage)` | "I scaled Time and Amount with `RobustScaler`, ran an unsupervised Isolation Forest to spot anomalies without labels, and then wrapped SMOTE inside an `imblearn` Pipeline so synthetic fraud samples are generated strictly on training folds—never leaking into the test set." |
| **0:38–0:58** | **Evaluation Results** | Zoom into `model_comparison_pr_cm.png` showing 4 confusion matrices + PR-AUC curves | `LogReg+SMOTE: 0.9480 PR-AUC | 92.59% Recall` / `RF+SMOTE: 0.9259 F1-Score` | "Look at the test results across 6,000 transactions: Isolation Forest caught 16 of 27 frauds completely unsupervised. Adding SMOTE boosted Logistic Regression recall to 92.59% with the highest PR-AUC of 0.9480, while Random Forest plus SMOTE achieved a 0.9259 F1-score with only 2 false alarms." |
| **0:58–1:15** | **Outcome & Closing** | Show saved `best_fraud_detection_model.joblib` + Growfinix Closing Screen | `Growfinix ML Internship • Month 1` / `github.com/akshith4578-cpu` | "Handling imbalanced data properly is what makes real-world financial ML reliable. Explore the complete code and notebooks in my Growfinix GitHub repository!" |

---

## Recording & Editing Instructions (OBS Studio + CapCut)
1. **OBS Studio**: Record `Project-2-Credit-Card-Fraud-Detection/notebook.ipynb` execution + zoom onto `ImbPipeline` code block and `results/model_comparison_pr_cm.png`.
2. **CapCut**: Highlight the Precision-Recall curve panel with a subtle callout box around `0.9480` PR-AUC, keep BGM at `-20 dB`, export `1080p MP4`.

---

## LinkedIn Post Caption

```text
💳 Project 2/5 Complete — Credit Card Fraud Detection on Imbalanced Data (Growfinix ML Internship)

A model with 99.55% accuracy can still catch 0% of fraud! 🚨

For Project 2 of my Growfinix Machine Learning internship, I tackled extreme class imbalance (0.45% fraud across 30,000 anonymized PCA-structured transactions):

🔹 Preprocessing: Scaled `Time` and `Amount` using `RobustScaler` to handle extreme transaction outliers.
🔹 Unsupervised Baseline: Applied `IsolationForest` to detect anomalies without ground-truth labels.
🔹 Leak-Free Oversampling: Applied `SMOTE` strictly inside `imblearn.pipeline.Pipeline` during training—never touching the test set.

📊 Verified Test Results (6,000 Transactions | 27 Frauds):
• Isolation Forest (Unsupervised): 0.6038 F1 | 0.6804 PR-AUC (16/27 caught)
• LogReg (No SMOTE): 0.9231 F1 | 0.9441 PR-AUC (88.89% Recall)
• LogReg + SMOTE: 0.8197 F1 | 0.9480 PR-AUC (92.59% Recall)
• Random Forest + SMOTE: 0.9259 F1 | 0.9100 PR-AUC (92.59% Precision & Recall, only 2 false alarms!)

🔗 Full Python code, Jupyter Notebook & charts:
https://github.com/akshith4578-cpu/Growfinix-ML-Predictive-Analytics

#MachineLearning #FraudDetection #ImbalancedData #SMOTE #FinTech #DataScience #Python #Growfinix #ScikitLearn
```
