"""
End-to-end training, evaluation, visualization, and model saving script
for Project 1: Healthcare - Heart Disease Prediction (Classification).

EDUCATIONAL DISCLAIMER:
This model is built solely for educational purposes as part of the Growfinix
Machine Learning Internship. It is NOT a medical diagnostic tool and must NOT
be used for clinical decision-making.
"""

import json
from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import CalibratedClassifierCV
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from data_preprocessing import load_and_clean_data, split_features_target

sns.set_theme(style="whitegrid", palette="Set2")

FEATURE_LABELS = {
    "age": "Age (years)",
    "sex": "Biological Sex (1=Male)",
    "cp": "Chest Pain Type (1-4)",
    "trestbps": "Resting BP (mm Hg)",
    "chol": "Cholesterol (mg/dl)",
    "fbs": "Fasting Blood Sugar >120",
    "restecg": "Resting ECG",
    "thalach": "Max Heart Rate (thalach)",
    "exang": "Exercise Induced Angina",
    "oldpeak": "ST Depression (oldpeak)",
    "slope": "ST Slope",
    "ca": "Major Vessels (ca)",
    "thal": "Thalassemia (thal)",
}


def generate_eda_visualizations(df: pd.DataFrame, results_dir: Path) -> None:
    """Create and save exploratory data analysis charts."""
    results_dir.mkdir(parents=True, exist_ok=True)

    # 1. Target class distribution + Age distribution by target
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    target_counts = df["target"].value_counts().sort_index()
    bars = axes[0].bar(
        ["No Heart Disease (0)", "Heart Disease (1)"],
        target_counts.values,
        color=["#2a9d8f", "#e76f51"],
        edgecolor="black",
    )
    axes[0].set_title("Heart Disease Target Distribution", fontsize=13, fontweight="bold")
    axes[0].set_ylabel("Patient Count")
    for bar in bars:
        h = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width() / 2, h + 3, f"{int(h)}", ha="center", fontweight="bold")

    sns.histplot(
        data=df,
        x="age",
        hue="target",
        kde=True,
        bins=18,
        palette={0: "#2a9d8f", 1: "#e76f51"},
        ax=axes[1],
    )
    axes[1].set_title("Age Distribution by Heart Disease Status", fontsize=13, fontweight="bold")
    axes[1].set_xlabel("Age (years)")
    axes[1].legend(title="Target", labels=["Heart Disease (1)", "No Disease (0)"])

    plt.tight_layout()
    plt.savefig(results_dir / "eda_target_and_age.png", dpi=150)
    plt.close()

    # 2. Key clinical parameters comparison
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    params = [
        ("trestbps", "Resting Blood Pressure (mm Hg)"),
        ("chol", "Serum Cholesterol (mg/dl)"),
        ("thalach", "Max Heart Rate Achieved"),
        ("oldpeak", "ST Depression (oldpeak)"),
    ]
    for ax, (col, title) in zip(axes.ravel(), params):
        sns.boxplot(
            data=df,
            x="target",
            y=col,
            hue="target",
            palette={0: "#2a9d8f", 1: "#e76f51"},
            legend=False,
            ax=ax,
        )
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["No Disease (0)", "Heart Disease (1)"])
        ax.set_xlabel("")

    plt.suptitle("Key Health Parameters vs. Heart Disease Risk", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(results_dir / "eda_health_parameters.png", dpi=150, bbox_inches="tight")
    plt.close()

    # 3. Correlation heatmap
    plt.figure(figsize=(11, 8.5))
    corr = df.corr(numeric_only=True)
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(
        corr,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        linewidths=0.5,
        cbar_kws={"shrink": 0.8},
    )
    plt.title("Feature Correlation Matrix (UCI Cleveland Heart Disease)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(results_dir / "eda_correlation_heatmap.png", dpi=150)
    plt.close()


def evaluate_model(name: str, pipeline: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    """Compute classification metrics and return predictions and probabilities."""
    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]
    cm = confusion_matrix(y_test, y_pred)

    return {
        "model": name,
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred)),
        "recall": float(recall_score(y_test, y_pred)),
        "f1_score": float(f1_score(y_test, y_pred)),
        "roc_auc": float(roc_auc_score(y_test, y_prob)),
        "confusion_matrix": cm.tolist(),
        "classification_report": classification_report(y_test, y_pred, digits=4),
        "y_pred": y_pred,
        "y_prob": y_prob,
    }


def plot_model_evaluation(eval_results: list[dict], y_test: pd.Series, results_dir: Path) -> None:
    """Plot confusion matrices and combined ROC curve comparison."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    for idx, res in enumerate(eval_results):
        cm = np.array(res["confusion_matrix"])
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            ax=axes[idx],
            xticklabels=["No Disease", "Disease"],
            yticklabels=["No Disease", "Disease"],
        )
        axes[idx].set_title(f"{res['model']}\nConfusion Matrix", fontsize=12, fontweight="bold")
        axes[idx].set_xlabel("Predicted Label")
        axes[idx].set_ylabel("True Label")

    # ROC Curves
    colors = ["#1d3557", "#e63946"]
    for res, color in zip(eval_results, colors):
        fpr, tpr, _ = roc_curve(y_test, res["y_prob"])
        axes[2].plot(
            fpr,
            tpr,
            color=color,
            lw=2.2,
            label=f"{res['model']} (AUC = {res['roc_auc']:.3f})",
        )
    axes[2].plot([0, 1], [0, 1], "k--", lw=1.2, label="Random Baseline")
    axes[2].set_title("ROC Curve Comparison", fontsize=12, fontweight="bold")
    axes[2].set_xlabel("False Positive Rate")
    axes[2].set_ylabel("True Positive Rate")
    axes[2].legend(loc="lower right")

    plt.tight_layout()
    plt.savefig(results_dir / "model_comparison_eval.png", dpi=150)
    plt.close()


def plot_feature_importance(
    log_reg_pipe: Pipeline,
    svm_pipe: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    results_dir: Path,
) -> pd.DataFrame:
    """Plot standardized Logistic Regression coefficients and SVM permutation importance."""
    feature_names = list(X_test.columns)
    coefs = log_reg_pipe.named_steps["classifier"].coef_[0]
    perm = permutation_importance(
        svm_pipe, X_test, y_test, n_repeats=30, random_state=42, scoring="roc_auc"
    )

    importance_df = pd.DataFrame(
        {
            "feature": feature_names,
            "label": [FEATURE_LABELS.get(f, f) for f in feature_names],
            "logreg_coef": coefs,
            "logreg_abs_coef": np.abs(coefs),
            "svm_perm_importance": perm.importances_mean,
        }
    ).sort_values("logreg_abs_coef", ascending=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    bar_colors = ["#e76f51" if c > 0 else "#2a9d8f" for c in importance_df["logreg_coef"]]
    axes[0].barh(importance_df["label"], importance_df["logreg_coef"], color=bar_colors, edgecolor="black")
    axes[0].axvline(0, color="black", linewidth=0.9)
    axes[0].set_title("Logistic Regression Standardized Coefficients\n(+ Increases Risk, - Decreases Risk)", fontsize=11.5, fontweight="bold")
    axes[0].set_xlabel("Coefficient Weight")

    svm_sorted = importance_df.sort_values("svm_perm_importance", ascending=True)
    axes[1].barh(
        svm_sorted["label"],
        svm_sorted["svm_perm_importance"],
        color="#457b9d",
        edgecolor="black",
    )
    axes[1].set_title("SVM Permutation Importance (ROC-AUC Drop)", fontsize=11.5, fontweight="bold")
    axes[1].set_xlabel("Mean Decrease in ROC-AUC")

    plt.tight_layout()
    plt.savefig(results_dir / "feature_importance.png", dpi=150)
    plt.close()

    return importance_df.sort_values("logreg_abs_coef", ascending=False)


def main() -> None:
    project_dir = Path(__file__).resolve().parent.parent
    dataset_dir = project_dir / "dataset"
    models_dir = project_dir / "models"
    results_dir = project_dir / "results"
    models_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("PROJECT 1: HEALTHCARE - HEART DISEASE PREDICTION")
    print("DISCLAIMER: Educational ML model only - NOT a medical diagnostic tool.")
    print("=" * 70)

    # 1-4. Load, clean, and handle missing values
    raw_df, cleaned_df, cleaning_summary = load_and_clean_data(dataset_dir)
    print("\nData Cleaning Summary:", json.dumps(cleaning_summary, indent=2))

    # 5-6. EDA Visualizations
    generate_eda_visualizations(cleaned_df, results_dir)
    print(f"Saved EDA visualizations to {results_dir}")

    # Split from raw_df (with target binarized & duplicates removed) so pipeline handles
    # imputation + scaling strictly on training folds without data leakage
    model_df = raw_df.drop_duplicates().copy()
    model_df["target"] = (model_df["target"] > 0).astype(int)
    X_train, X_test, y_train, y_test = split_features_target(model_df)

    # 7-8. Feature Scaling + Model Pipelines
    log_reg_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(max_iter=1000, C=1.0, random_state=42)),
        ]
    )

    svm_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "classifier",
                CalibratedClassifierCV(
                    SVC(kernel="rbf", C=1.0, gamma="scale", random_state=42),
                    ensemble=False,
                ),
            ),
        ]
    )

    log_reg_pipe.fit(X_train, y_train)
    svm_pipe.fit(X_train, y_train)

    # 9-10. Compare & Evaluate Models
    res_lr = evaluate_model("Logistic Regression", log_reg_pipe, X_test, y_test)
    res_svm = evaluate_model("SVM (RBF Kernel)", svm_pipe, X_test, y_test)
    eval_results = [res_lr, res_svm]

    plot_model_evaluation(eval_results, y_test, results_dir)

    # 11. Feature Importance
    importance_df = plot_feature_importance(log_reg_pipe, svm_pipe, X_test, y_test, results_dir)
    importance_df.to_csv(results_dir / "feature_importance.csv", index=False)

    # 12. Save models
    joblib.dump(log_reg_pipe, models_dir / "logistic_regression_pipeline.joblib")
    joblib.dump(svm_pipe, models_dir / "svm_pipeline.joblib")

    best_res = max(eval_results, key=lambda r: (r["roc_auc"], r["f1_score"]))
    best_pipe = log_reg_pipe if best_res["model"] == "Logistic Regression" else svm_pipe
    joblib.dump(best_pipe, models_dir / "best_heart_disease_model.joblib")

    # Save structured evaluation metrics
    metrics_export = {
        "disclaimer": "Educational prediction model only. Not a medical diagnostic tool.",
        "cleaning_summary": cleaning_summary,
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "best_model": best_res["model"],
        "models": [
            {
                k: v
                for k, v in res.items()
                if k not in ("y_pred", "y_prob")
            }
            for res in eval_results
        ],
        "top_features_by_logreg_abs_coef": importance_df[
            ["feature", "label", "logreg_coef", "svm_perm_importance"]
        ]
        .head(6)
        .to_dict(orient="records"),
    }
    with open(results_dir / "evaluation_report.json", "w", encoding="utf-8") as f:
        json.dump(metrics_export, f, indent=2)

    comparison_table = pd.DataFrame(
        [
            {
                "Model": r["model"],
                "Accuracy": round(r["accuracy"], 4),
                "Precision": round(r["precision"], 4),
                "Recall": round(r["recall"], 4),
                "F1-Score": round(r["f1_score"], 4),
                "ROC-AUC": round(r["roc_auc"], 4),
            }
            for r in eval_results
        ]
    )
    print("\nModel Comparison:")
    print(comparison_table.to_string(index=False))
    print(f"\nBest Model: {best_res['model']} (saved to models/best_heart_disease_model.joblib)")


if __name__ == "__main__":
    main()
