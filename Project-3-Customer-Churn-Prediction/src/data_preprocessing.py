"""
Data cleaning, feature engineering, and train/test splitting utilities
for Project 3: E-Commerce / Subscription - Customer Churn Prediction.
"""

from pathlib import Path
import urllib.request
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

TELCO_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)

ADDON_SERVICES = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]


def load_and_clean_churn_data(dataset_dir: Path) -> tuple[pd.DataFrame, dict]:
    """Load Telco Customer Churn CSV, clean types/missing values, and engineer features."""
    csv_path = dataset_dir / "Telco-Customer-Churn.csv"
    if not csv_path.exists():
        dataset_dir.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(TELCO_URL, csv_path)

    raw_df = pd.read_csv(csv_path)
    df = raw_df.drop_duplicates().copy()

    # Coerce TotalCharges blanks (" ") to numeric NaN
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    missing_total_charges = int(df["TotalCharges"].isna().sum())

    # Customers with tenure == 0 have TotalCharges missing -> fill with 0.0
    df["TotalCharges"] = df["TotalCharges"].fillna(0.0)

    # Encode target Churn -> 1/0
    df["Churn"] = (df["Churn"].astype(str).str.strip() == "Yes").astype(int)

    # Feature Engineering
    df["AvgMonthlySpend"] = np.where(
        df["tenure"] > 0, df["TotalCharges"] / df["tenure"], df["MonthlyCharges"]
    )
    df["ChargeRatio"] = df["MonthlyCharges"] / (df["AvgMonthlySpend"] + 1e-5)
    df["NumServices"] = (df[ADDON_SERVICES] == "Yes").sum(axis=1)
    df["IsAutoPay"] = df["PaymentMethod"].str.contains("automatic", case=False).astype(int)
    df["TenureGroup"] = pd.cut(
        df["tenure"],
        bins=[-1, 12, 24, 48, 120],
        labels=["0-12m", "13-24m", "25-48m", "49m+"],
    ).astype(str)

    # Drop identifier column
    if "customerID" in df.columns:
        df = df.drop(columns=["customerID"])

    summary = {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "missing_total_charges_fixed": missing_total_charges,
        "churn_rate": round(float(df["Churn"].mean()), 4),
        "churn_counts": df["Churn"].value_counts().to_dict(),
    }
    return df, summary


def split_churn_data(df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42):
    """Stratified train/test split for customer churn prediction."""
    X = df.drop(columns=["Churn"])
    y = df["Churn"]
    return train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
