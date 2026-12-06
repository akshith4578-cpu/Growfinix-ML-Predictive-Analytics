# Project 2: Finance – Credit Card Fraud Detection (Imbalanced Data)

> **Privacy Note**: This project uses anonymized PCA-transformed transaction data (`Time, V1..V28, Amount, Class`) with zero real customer or financial information.

## Objective
Detect potentially fraudulent credit card transactions under severe class imbalance (`0.45%` fraud), compare unsupervised anomaly detection (**Isolation Forest**) against supervised classifiers with and without **SMOTE**, and evaluate models using **PR-AUC**, **Precision**, **Recall**, **F1-Score**, and **Confusion Matrices**.

## Why Accuracy Alone Is Misleading
In severely imbalanced datasets (`29,865` legitimate vs. `135` fraudulent transactions = `99.55%` legitimate), a trivial model that predicts **every transaction as legitimate** automatically scores **99.55% accuracy** while catching **0% of fraud**. In fraud detection, missed fraud (False Negatives) is far more costly than false alarms (False Positives), so **Precision, Recall, F1-Score, and PR-AUC** must guide model selection.

## Dataset
- **Included Sample**: `dataset/creditcard_fraud_sample.csv` (`30,000` transactions, `135` frauds / `0.45%`, exact ULB PCA schema)
- **Public Reference**: [Kaggle Credit Card Fraud Detection (`mlg-ulb/creditcardfraud`)](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) — drop `creditcard.csv` into `dataset/` to run directly on the full 284,807-row benchmark.

## Tech Stack
- Python, Pandas, NumPy, Matplotlib, Seaborn
- Scikit-learn (`RobustScaler`, `ColumnTransformer`, `IsolationForest`, `LogisticRegression`, `RandomForestClassifier`)
- Imbalanced-learn (`SMOTE`, `imblearn.pipeline.Pipeline`)
- Joblib

## Methodology
1. **Imbalance & Distribution Analysis**: Visualized class imbalance on a log scale, `log(1 + Amount)` density, and latent PCA feature separation (`V14`).
2. **Leak-Free Preprocessing**: Stratified 80/20 split (`24,000` train / `6,000` test, `27` test frauds) and `RobustScaler` on `Time` and `Amount`.
3. **Isolation Forest**: Unsupervised anomaly detector fit on `X_train` with `contamination` matched to training fraud prevalence.
4. **SMOTE Inside Training Pipeline**: Applied `SMOTE` strictly inside `imblearn.pipeline.Pipeline` during `.fit()` so synthetic samples never leak into the test set.
5. **Model Comparison & Persistence**: Compared 4 models and saved `models/best_fraud_detection_model.joblib`.

## Evaluation Results (Test Set: 6,000 Transactions, 27 Frauds)

| Model | Accuracy | Precision | Recall | F1-Score | PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Isolation Forest (Unsupervised) | 0.9965 | 0.6154 | 0.5926 | 0.6038 | 0.6804 |
| LogReg (No SMOTE) | 0.9993 | **0.9600** | 0.8889 | 0.9231 | 0.9441 |
| **LogReg + SMOTE** | 0.9982 | 0.7353 | **0.9259** | 0.8197 | **0.9480** |
| **Random Forest + SMOTE** | **0.9993** | 0.9259 | **0.9259** | **0.9259** | 0.9100 |

- **Key Insights**:
  - **Isolation Forest** caught 16 of 27 frauds without seeing any labels (`PR-AUC = 0.6804`).
  - **SMOTE** increased Logistic Regression fraud recall from `88.89%` (`24/27`) to `92.59%` (`25/27`) and achieved the highest **PR-AUC (`0.9480`)**.
  - **Random Forest + SMOTE** achieved the best overall **F1-Score (`0.9259`)**, catching `25/27` frauds with only `2` false positives!

## Visualizations

| Class Imbalance & Feature Distributions | Confusion Matrices & Precision-Recall Curves |
| :---: | :---: |
| ![EDA Distributions](results/eda_class_imbalance_and_distributions.png) | ![Model Comparison](results/model_comparison_pr_cm.png) |

## How to Run
```bash
cd Project-2-Credit-Card-Fraud-Detection
python src/train_and_evaluate.py
```
Or open and execute `notebook.ipynb`.
