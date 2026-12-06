"""
End-to-end training, anomaly detection, SMOTE oversampling, and evaluation
for Project 2: Finance - Credit Card Fraud Detection (Imbalanced Data).

Key concepts demonstrated:
1. Why Accuracy is misleading on imbalanced datasets ("Accuracy Paradox").
2. Unsupervised anomaly detection via Isolation Forest.
3. Applying SMOTE strictly inside the training pipeline (zero test leakage).
4. Evaluating with Precision, Recall, F1-Score, PR-AUC, and Confusion Matrices.
"""

import json
from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

from data_preprocessing import load_fraud_data, split_fraud_data

sns.set_theme(style="whitegrid")


def generate_eda_visualizations(df: pd.DataFrame, results_dir: Path) -> None:
    """Visualize class imbalance and legitimate vs. fraudulent transaction distributions."""
    results_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))

    # 1. Severe Class Imbalance (log scale annotations)
    counts = df["Class"].value_counts().sort_index()
    bars = axes[0].bar(
        ["Legitimate (0)", "Fraudulent (1)"],
        counts.values,
        color=["#2a9d8f", "#e63946"],
        edgecolor="black",
    )
    axes[0].set_yscale("log")
    axes[0].set_title("Class Distribution (Log Scale)", fontsize=12.5, fontweight="bold")
    axes[0].set_ylabel("Transaction Count (log)")
    for b, cnt in zip(bars, counts.values):
        pct = cnt / len(df) * 100
        axes[0].text(
            b.get_x() + b.get_width() / 2,
            cnt * 1.15,
            f"{cnt:,}\n({pct:.2f}%)",
            ha="center",
            fontsize=9.5,
            fontweight="bold",
        )
    axes[0].set_ylim(top=counts.max() * 3)

    # 2. Transaction Amount Distribution (log1p)
    plot_df = df.copy()
    plot_df["LogAmount"] = np.log1p(plot_df["Amount"])
    sns.kdeplot(
        data=plot_df[plot_df["Class"] == 0],
        x="LogAmount",
        label="Legitimate (0)",
        color="#2a9d8f",
        fill=True,
        alpha=0.35,
        ax=axes[1],
    )
    sns.kdeplot(
        data=plot_df[plot_df["Class"] == 1],
        x="LogAmount",
        label="Fraudulent (1)",
        color="#e63946",
        fill=True,
        alpha=0.35,
        ax=axes[1],
    )
    axes[1].set_title("Log(1 + Amount) Density by Class", fontsize=12.5, fontweight="bold")
    axes[1].set_xlabel("log(1 + Transaction Amount)")
    axes[1].legend()

    # 3. Key Discriminative PCA Feature (V14) Distribution
    sns.boxplot(
        data=df,
        x="Class",
        y="V14",
        hue="Class",
        palette={0: "#2a9d8f", 1: "#e63946"},
        legend=False,
        ax=axes[2],
    )
    axes[2].set_title("Feature V14 Distribution by Class", fontsize=12.5, fontweight="bold")
    axes[2].set_xticks([0, 1])
    axes[2].set_xticklabels(["Legitimate (0)", "Fraudulent (1)"])
    axes[2].set_xlabel("")

    plt.tight_layout()
    plt.savefig(results_dir / "eda_class_imbalance_and_distributions.png", dpi=150)
    plt.close()


def compute_metrics(name: str, y_test: pd.Series, y_pred: np.ndarray, y_score: np.ndarray) -> dict:
    """Compute imbalanced classification metrics including PR-AUC."""
    return {
        "model": name,
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_test, y_pred, zero_division=0)),
        "pr_auc": float(average_precision_score(y_test, y_score)),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "y_pred": y_pred,
        "y_score": y_score,
    }


def plot_evaluation_results(eval_results: list[dict], y_test: pd.Series, results_dir: Path) -> None:
    """Plot confusion matrices for all models plus combined Precision-Recall curves."""
    n_models = len(eval_results)
    fig, axes = plt.subplots(1, n_models + 1, figsize=(4.5 * (n_models + 1), 4.6))

    for idx, res in enumerate(eval_results):
        cm = np.array(res["confusion_matrix"])
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Reds" if "Isolation" in res["model"] else "Blues",
            cbar=False,
            ax=axes[idx],
            xticklabels=["Legit", "Fraud"],
            yticklabels=["Legit", "Fraud"],
        )
        axes[idx].set_title(
            f"{res['model']}\nF1={res['f1_score']:.3f} | PR-AUC={res['pr_auc']:.3f}",
            fontsize=10.5,
            fontweight="bold",
        )
        axes[idx].set_xlabel("Predicted")
        axes[idx].set_ylabel("Actual")

    # Precision-Recall Curve panel
    colors = ["#6c757d", "#457b9d", "#2a9d8f", "#e63946"]
    pr_ax = axes[-1]
    for res, color in zip(eval_results, colors):
        prec, rec, _ = precision_recall_curve(y_test, res["y_score"])
        pr_ax.plot(rec, prec, lw=2, color=color, label=f"{res['model']} ({res['pr_auc']:.3f})")
    baseline_rate = float(y_test.mean())
    pr_ax.axhline(baseline_rate, color="black", linestyle="--", lw=1.2, label=f"No-Skill ({baseline_rate:.4f})")
    pr_ax.set_title("Precision-Recall Curve Comparison", fontsize=11, fontweight="bold")
    pr_ax.set_xlabel("Recall")
    pr_ax.set_ylabel("Precision")
    pr_ax.legend(loc="lower left", fontsize=8.2)

    plt.tight_layout()
    plt.savefig(results_dir / "model_comparison_pr_cm.png", dpi=150)
    plt.close()


def main() -> None:
    project_dir = Path(__file__).resolve().parent.parent
    dataset_dir = project_dir / "dataset"
    models_dir = project_dir / "models"
    results_dir = project_dir / "results"
    models_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("PROJECT 2: FINANCE - CREDIT CARD FRAUD DETECTION (IMBALANCED DATA)")
    print("=" * 72)

    df, data_source = load_fraud_data(dataset_dir)
    fraud_count = int((df["Class"] == 1).sum())
    legit_count = int((df["Class"] == 0).sum())
    fraud_pct = fraud_count / len(df) * 100

    print(f"Dataset Source : {data_source}")
    print(f"Total Rows     : {len(df):,}")
    print(f"Legitimate (0) : {legit_count:,} ({100 - fraud_pct:.2f}%)")
    print(f"Fraudulent (1) : {fraud_count:,} ({fraud_pct:.2f}%)")
    print(
        f"\nWhy Accuracy Is Misleading: A dummy model predicting all transactions as "
        f"Legitimate achieves {100 - fraud_pct:.2f}% accuracy but catches 0% of fraud!"
    )

    generate_eda_visualizations(df, results_dir)

    X_train, X_test, y_train, y_test = split_fraud_data(df, test_size=0.2, random_state=42)
    train_fraud_rate = float(y_train.mean())

    # Preprocess Time & Amount with RobustScaler (resistant to large transaction outliers)
    preprocessor = ColumnTransformer(
        transformers=[("scale_time_amt", RobustScaler(), ["Time", "Amount"])],
        remainder="passthrough",
    )

    eval_results = []

    # 1. Isolation Forest (Unsupervised Anomaly Detection)
    iso_pipe = Pipeline(
        steps=[
            ("prep", preprocessor),
            (
                "iso_forest",
                IsolationForest(
                    n_estimators=200,
                    contamination=train_fraud_rate,
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    iso_pipe.fit(X_train)
    iso_raw_pred = iso_pipe.predict(X_test)  # -1 = anomaly (fraud), 1 = normal
    iso_pred = np.where(iso_raw_pred == -1, 1, 0)
    # Higher score should indicate higher fraud probability -> negate decision_function
    iso_score = -iso_pipe.decision_function(X_test)
    eval_results.append(compute_metrics("Isolation Forest", y_test, iso_pred, iso_score))

    # 2. Baseline Logistic Regression (Without SMOTE)
    lr_base_pipe = Pipeline(
        steps=[
            ("prep", preprocessor),
            ("clf", LogisticRegression(max_iter=1000, random_state=42)),
        ]
    )
    lr_base_pipe.fit(X_train, y_train)
    eval_results.append(
        compute_metrics(
            "LogReg (No SMOTE)",
            y_test,
            lr_base_pipe.predict(X_test),
            lr_base_pipe.predict_proba(X_test)[:, 1],
        )
    )

    # 3. Logistic Regression + SMOTE (SMOTE applied ONLY inside training pipeline!)
    lr_smote_pipe = ImbPipeline(
        steps=[
            ("prep", preprocessor),
            ("smote", SMOTE(random_state=42)),
            ("clf", LogisticRegression(max_iter=1000, random_state=42)),
        ]
    )
    lr_smote_pipe.fit(X_train, y_train)
    eval_results.append(
        compute_metrics(
            "LogReg + SMOTE",
            y_test,
            lr_smote_pipe.predict(X_test),
            lr_smote_pipe.predict_proba(X_test)[:, 1],
        )
    )

    # 4. Random Forest + SMOTE (SMOTE applied ONLY inside training pipeline!)
    rf_smote_pipe = ImbPipeline(
        steps=[
            ("prep", preprocessor),
            ("smote", SMOTE(random_state=42)),
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=150,
                    max_depth=12,
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    rf_smote_pipe.fit(X_train, y_train)
    eval_results.append(
        compute_metrics(
            "Random Forest + SMOTE",
            y_test,
            rf_smote_pipe.predict(X_test),
            rf_smote_pipe.predict_proba(X_test)[:, 1],
        )
    )

    plot_evaluation_results(eval_results, y_test, results_dir)

    # Select best supervised model primarily by PR-AUC and F1-Score
    supervised_map = {
        "LogReg (No SMOTE)": lr_base_pipe,
        "LogReg + SMOTE": lr_smote_pipe,
        "Random Forest + SMOTE": rf_smote_pipe,
    }
    supervised_results = [r for r in eval_results if r["model"] in supervised_map]
    best_res = max(supervised_results, key=lambda r: (r["pr_auc"], r["f1_score"]))
    best_model = supervised_map[best_res["model"]]

    joblib.dump(iso_pipe, models_dir / "isolation_forest_pipeline.joblib")
    joblib.dump(lr_smote_pipe, models_dir / "logreg_smote_pipeline.joblib")
    joblib.dump(rf_smote_pipe, models_dir / "rf_smote_pipeline.joblib")
    joblib.dump(best_model, models_dir / "best_fraud_detection_model.joblib")

    report = {
        "dataset_source": data_source,
        "total_samples": int(len(df)),
        "legitimate_count": legit_count,
        "fraud_count": fraud_count,
        "fraud_percentage": round(fraud_pct, 4),
        "dummy_all_legit_accuracy": round((100 - fraud_pct) / 100, 4),
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "best_model": best_res["model"],
        "models": [
            {k: v for k, v in r.items() if k not in ("y_pred", "y_score")}
            for r in eval_results
        ],
    }
    with open(results_dir / "evaluation_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    table = pd.DataFrame(
        [
            {
                "Model": r["model"],
                "Accuracy": round(r["accuracy"], 4),
                "Precision": round(r["precision"], 4),
                "Recall": round(r["recall"], 4),
                "F1-Score": round(r["f1_score"], 4),
                "PR-AUC": round(r["pr_auc"], 4),
            }
            for r in eval_results
        ]
    )
    print("\nModel Comparison (Test Set):")
    print(table.to_string(index=False))
    print(f"\nBest Supervised Model: {best_res['model']} (saved to models/best_fraud_detection_model.joblib)")


if __name__ == "__main__":
    main()
