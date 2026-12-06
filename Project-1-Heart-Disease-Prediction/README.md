# Project 1: Healthcare – Heart Disease Prediction (Classification)

> **Educational Disclaimer**: This project and its trained models are built strictly for **educational and portfolio purposes** as part of the Growfinix Machine Learning Internship. They are **not** medical diagnostic tools and must **never** be used for real clinical diagnosis or medical decision-making.

## Objective
Predict the risk of heart disease (`0` = No Disease, `1` = Heart Disease Present) using anonymized patient health metrics while mastering data cleaning, missing-value imputation, feature scaling, and binary classification with **Logistic Regression** and **Support Vector Machine (SVM)**.

## Dataset
- **Source**: [UCI Machine Learning Repository – Heart Disease (Cleveland)](https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data)
- **Records**: 303 patient samples, 13 clinical features, 1 binary target (`164` negative, `139` positive)
- **Data Cleaning**: Replaced `?` markers with `NaN`, binarized diagnosis scores (`1–4` -> `1`), checked duplicates (`0` duplicates), and applied median imputation inside the scikit-learn `Pipeline` (6 missing values total: `ca` = 4, `thal` = 2) with zero data leakage.

## Tech Stack
- Python, Pandas, NumPy
- Matplotlib, Seaborn
- Scikit-learn (`SimpleImputer`, `StandardScaler`, `Pipeline`, `LogisticRegression`, `SVC`, `permutation_importance`)
- Joblib

## Methodology
1. **Data Loading & Cleaning**: Loaded raw `processed.cleveland.data`, assigned clinical column names, handled `?` missing markers, and binarized the diagnosis target.
2. **Exploratory Data Analysis (EDA)**: Inspected class balance, age distribution, clinical boxplots (`trestbps`, `chol`, `thalach`, `oldpeak`), and feature correlations.
3. **Preprocessing & Scaling**: Stratified 80/20 train-test split (`242` train / `61` test) followed by `SimpleImputer(strategy="median")` and `StandardScaler()` inside modeling pipelines.
4. **Model Training & Comparison**: Trained Logistic Regression and RBF-kernel SVM and evaluated Accuracy, Precision, Recall, F1-Score, Confusion Matrix, and ROC-AUC.
5. **Feature Interpretation & Persistence**: Analyzed standardized Logistic Regression coefficients and SVM permutation importance, and saved the trained pipelines with `joblib`.

## Evaluation Results (Test Set: 61 Samples)

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | **0.8689** | **0.8125** | **0.9286** | **0.8667** | **0.9513** |
| SVM (RBF Kernel) | 0.8689 | 0.8125 | 0.9286 | 0.8667 | 0.9437 |

- **Best Model**: **Logistic Regression** achieved **86.89% accuracy**, **92.86% recall** (catching 26 of 28 positive cases in the test set), and **0.9513 ROC-AUC**.
- **Top Predictive Features**: Number of major vessels (`ca`), thalassemia (`thal`), biological sex (`sex`), chest pain type (`cp`), exercise-induced angina (`exang`), and ST slope (`slope`).

## Visualizations

| EDA: Target & Age | Key Health Parameters |
| :---: | :---: |
| ![Target and Age](results/eda_target_and_age.png) | ![Health Parameters](results/eda_health_parameters.png) |

| Correlation Matrix | Model Comparison & ROC | Feature Importance |
| :---: | :---: | :---: |
| ![Correlation Heatmap](results/eda_correlation_heatmap.png) | ![Model Comparison](results/model_comparison_eval.png) | ![Feature Importance](results/feature_importance.png) |

## How to Run
```bash
cd Project-1-Heart-Disease-Prediction
python src/train_and_evaluate.py
```
Or open and run `notebook.ipynb` in Jupyter Notebook / VS Code.
