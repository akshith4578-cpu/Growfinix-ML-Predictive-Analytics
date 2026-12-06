"""
End-to-end EDA, feature engineering evaluation, Random Forest & XGBoost training,
and churn driver analysis for Project 3: E-Commerce - Customer Churn Prediction.
"""

import json
from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from data_preprocessing import load_and_clean_churn_data, split_churn_data

sns.set_theme(style="whitegrid")


def generate_eda_visualizations(df: pd.DataFrame, results_dir: Path) -> None:
    """Create EDA charts highlighting key customer churn behavioral patterns."""
    results_dir.mkdir(parents=True, exist_ok=True)

    # 1. Churn overview: Contract type, Tenure group, Payment method, MonthlyCharges
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.5))

    contract_churn = df.groupby("Contract")["Churn"].mean().sort_values(ascending=False) * 100
    sns.barplot(x=contract_churn.index, y=contract_churn.values, hue=contract_churn.index,
                palette="Reds_r", legend=False, ax=axes[0, 0])
    axes[0, 0].set_title("Churn Rate by Contract Type (%)", fontsize=12, fontweight="bold")
    axes[0, 0].set_ylabel("Churn Rate (%)")
    for p in axes[0, 0].patches:
        axes[0, 0].text(p.get_x() + p.get_width() / 2, p.get_height() + 1, f"{p.get_height():.1f}%", ha="center", fontweight="bold")

    tenure_order = ["0-12m", "13-24m", "25-48m", "49m+"]
    tenure_churn = df.groupby("TenureGroup")["Churn"].mean().reindex(tenure_order) * 100
    sns.barplot(x=tenure_churn.index, y=tenure_churn.values, hue=tenure_churn.index,
                palette="Blues_r", legend=False, ax=axes[0, 1])
    axes[0, 1].set_title("Churn Rate by Customer Tenure Group (%)", fontsize=12, fontweight="bold")
    axes[0, 1].set_ylabel("Churn Rate (%)")
    for p in axes[0, 1].patches:
        axes[0, 1].text(p.get_x() + p.get_width() / 2, p.get_height() + 1, f"{p.get_height():.1f}%", ha="center", fontweight="bold")

    pay_churn = df.groupby("PaymentMethod")["Churn"].mean().sort_values(ascending=False) * 100
    sns.barplot(y=pay_churn.index, x=pay_churn.values, hue=pay_churn.index,
                palette="Oranges_r", legend=False, ax=axes[1, 0])
    axes[1, 0].set_title("Churn Rate by Payment Method (%)", fontsize=12, fontweight="bold")
    axes[1, 0].set_xlabel("Churn Rate (%)")

    sns.kdeplot(data=df[df["Churn"] == 0], x="MonthlyCharges", label="Retained (0)", color="#2a9d8f", fill=True, alpha=0.35, ax=axes[1, 1])
    sns.kdeplot(data=df[df["Churn"] == 1], x="MonthlyCharges", label="Churned (1)", color="#e63946", fill=True, alpha=0.35, ax=axes[1, 1])
    axes[1, 1].set_title("Monthly Charges Distribution by Churn Status", fontsize=12, fontweight="bold")
    axes[1, 1].legend()

    plt.suptitle("Customer Behavior Patterns Driving Churn", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(results_dir / "eda_churn_patterns.png", dpi=150, bbox_inches="tight")
    plt.close()


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Create preprocessing ColumnTransformer for numeric and categorical features."""
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()

    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, num_cols),
            ("cat", cat_pipe, cat_cols),
        ]
    )


def evaluate_classifier(name: str, pipe: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    """Evaluate classification metrics including ROC-AUC."""
    y_pred = pipe.predict(X_test)
    y_prob = pipe.predict_proba(X_test)[:, 1]
    return {
        "model": name,
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred)),
        "recall": float(recall_score(y_test, y_pred)),
        "f1_score": float(f1_score(y_test, y_pred)),
        "roc_auc": float(roc_auc_score(y_test, y_prob)),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "y_pred": y_pred,
        "y_prob": y_prob,
    }


def plot_model_comparison(eval_results: list[dict], y_test: pd.Series, results_dir: Path) -> None:
    """Plot confusion matrices and ROC curve comparison."""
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
            xticklabels=["Retained", "Churned"],
            yticklabels=["Retained", "Churned"],
        )
        axes[idx].set_title(
            f"{res['model']}\nAcc={res['accuracy']:.3f} | F1={res['f1_score']:.3f}",
            fontsize=11.5,
            fontweight="bold",
        )
        axes[idx].set_xlabel("Predicted")
        axes[idx].set_ylabel("Actual")

    colors = ["#2a9d8f", "#e76f51"]
    for res, color in zip(eval_results, colors):
        fpr, tpr, _ = roc_curve(y_test, res["y_prob"])
        axes[2].plot(fpr, tpr, color=color, lw=2.2, label=f"{res['model']} (AUC = {res['roc_auc']:.3f})")
    axes[2].plot([0, 1], [0, 1], "k--", lw=1.2, label="Random Baseline")
    axes[2].set_title("ROC Curve Comparison", fontsize=12, fontweight="bold")
    axes[2].set_xlabel("False Positive Rate")
    axes[2].set_ylabel("True Positive Rate")
    axes[2].legend(loc="lower right")

    plt.tight_layout()
    plt.savefig(results_dir / "model_comparison_eval.png", dpi=150)
    plt.close()


def plot_feature_importance(rf_pipe: Pipeline, xgb_pipe: Pipeline, results_dir: Path) -> pd.DataFrame:
    """Extract and plot top 15 feature importances for Random Forest and XGBoost."""
    feature_names = rf_pipe.named_steps["prep"].get_feature_names_out()
    clean_names = [n.replace("num__", "").replace("cat__", "") for n in feature_names]

    rf_imp = rf_pipe.named_steps["clf"].feature_importances_
    xgb_imp = xgb_pipe.named_steps["clf"].feature_importances_

    imp_df = pd.DataFrame(
        {
            "feature": clean_names,
            "rf_importance": rf_imp,
            "xgb_importance": xgb_imp,
        }
    )

    fig, axes = plt.subplots(1, 2, figsize=(15, 6.5))

    top_rf = imp_df.sort_values("rf_importance", ascending=True).tail(15)
    axes[0].barh(top_rf["feature"], top_rf["rf_importance"], color="#2a9d8f", edgecolor="black")
    axes[0].set_title("Random Forest – Top 15 Churn Drivers", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Gini Importance")

    top_xgb = imp_df.sort_values("xgb_importance", ascending=True).tail(15)
    axes[1].barh(top_xgb["feature"], top_xgb["xgb_importance"], color="#e76f51", edgecolor="black")
    axes[1].set_title("XGBoost – Top 15 Churn Drivers", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Gain Importance")

    plt.tight_layout()
    plt.savefig(results_dir / "feature_importance.png", dpi=150)
    plt.close()

    return imp_df.sort_values("xgb_importance", ascending=False)


def main() -> None:
    project_dir = Path(__file__).resolve().parent.parent
    dataset_dir = project_dir / "dataset"
    models_dir = project_dir / "models"
    results_dir = project_dir / "results"
    models_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("PROJECT 3: E-COMMERCE - CUSTOMER CHURN PREDICTION")
    print("=" * 70)

    df, summary = load_and_clean_churn_data(dataset_dir)
    print("Dataset Summary:", json.dumps(summary, indent=2))

    generate_eda_visualizations(df, results_dir)

    X_train, X_test, y_train, y_test = split_churn_data(df, test_size=0.2, random_state=42)
    preprocessor = build_preprocessor(X_train)

    rf_pipe = Pipeline(
        steps=[
            ("prep", preprocessor),
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=250,
                    max_depth=10,
                    min_samples_leaf=4,
                    class_weight="balanced",
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    neg_count = int((y_train == 0).sum())
    pos_count = int((y_train == 1).sum())
    scale_pos = neg_count / pos_count

    xgb_pipe = Pipeline(
        steps=[
            ("prep", build_preprocessor(X_train)),
            (
                "clf",
                XGBClassifier(
                    n_estimators=200,
                    max_depth=4,
                    learning_rate=0.06,
                    subsample=0.85,
                    colsample_bytree=0.85,
                    scale_pos_weight=scale_pos,
                    eval_metric="logloss",
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    rf_pipe.fit(X_train, y_train)
    xgb_pipe.fit(X_train, y_train)

    res_rf = evaluate_classifier("Random Forest", rf_pipe, X_test, y_test)
    res_xgb = evaluate_classifier("XGBoost", xgb_pipe, X_test, y_test)
    eval_results = [res_rf, res_xgb]

    plot_model_comparison(eval_results, y_test, results_dir)
    imp_df = plot_feature_importance(rf_pipe, xgb_pipe, results_dir)
    imp_df.to_csv(results_dir / "feature_importance.csv", index=False)

    best_res = max(eval_results, key=lambda r: (r["roc_auc"], r["f1_score"]))
    best_pipe = rf_pipe if best_res["model"] == "Random Forest" else xgb_pipe

    joblib.dump(rf_pipe, models_dir / "random_forest_churn.joblib")
    joblib.dump(xgb_pipe, models_dir / "xgboost_churn.joblib")
    joblib.dump(best_pipe, models_dir / "best_churn_model.joblib")

    report = {
        "summary": summary,
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "best_model": best_res["model"],
        "models": [
            {k: v for k, v in r.items() if k not in ("y_pred", "y_prob")}
            for r in eval_results
        ],
        "top_10_xgb_features": imp_df[["feature", "xgb_importance", "rf_importance"]].head(10).to_dict(orient="records"),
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
                "ROC-AUC": round(r["roc_auc"], 4),
            }
            for r in eval_results
        ]
    )
    print("\nModel Comparison (Test Set):")
    print(table.to_string(index=False))
    print(f"\nBest Model: {best_res['model']} (saved to models/best_churn_model.joblib)")


if __name__ == "__main__":
    main()
