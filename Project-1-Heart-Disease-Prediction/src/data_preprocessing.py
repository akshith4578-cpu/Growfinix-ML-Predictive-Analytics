"""
Data loading, cleaning, missing-value handling, and preprocessing utilities
for Project 1: Healthcare - Heart Disease Prediction.

Educational Disclaimer: This project is strictly for educational ML practice
and is NOT a medical diagnostic tool.
"""

from pathlib import Path
import urllib.request
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split

UCI_CLEVELAND_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/"
    "heart-disease/processed.cleveland.data"
)

COLUMN_NAMES = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
    "target",
]


def download_dataset(raw_path: Path) -> Path:
    """Download the public UCI Cleveland Heart Disease dataset if not cached."""
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    if not raw_path.exists():
        print(f"Downloading UCI Cleveland dataset to {raw_path}...")
        urllib.request.urlretrieve(UCI_CLEVELAND_URL, raw_path)
        print("Download complete.")
    return raw_path


def load_and_clean_data(dataset_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """
    Load the raw UCI Cleveland data, clean '?' missing markers, remove duplicates,
    binarize the target, and return (raw_df, cleaned_df, cleaning_summary).
    """
    raw_path = dataset_dir / "processed.cleveland.data"
    cleaned_path = dataset_dir / "heart_disease_cleaned.csv"

    download_dataset(raw_path)

    raw_df = pd.read_csv(raw_path, header=None, names=COLUMN_NAMES, na_values="?")
    missing_before = raw_df.isna().sum().to_dict()
    duplicates_before = int(raw_df.duplicated().sum())

    df = raw_df.copy()
    if duplicates_before > 0:
        df = df.drop_duplicates().reset_index(drop=True)

    # Convert original multi-class diagnosis (0-4) into binary risk label (0 or 1)
    df["target"] = (df["target"] > 0).astype(int)

    # Impute missing numeric/ordinal values with column median
    imputer = SimpleImputer(strategy="median")
    feature_cols = [c for c in COLUMN_NAMES if c != "target"]
    df[feature_cols] = imputer.fit_transform(df[feature_cols])

    # Cast discrete integer columns cleanly after imputation
    int_cols = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach", "exang", "slope", "ca", "thal", "target"]
    for col in int_cols:
        df[col] = df[col].round().astype(int)

    df.to_csv(cleaned_path, index=False)

    summary = {
        "rows_raw": int(len(raw_df)),
        "rows_cleaned": int(len(df)),
        "duplicates_removed": duplicates_before,
        "missing_values_before": {k: int(v) for k, v in missing_before.items() if v > 0},
        "missing_values_after": int(df.isna().sum().sum()),
        "target_distribution": df["target"].value_counts().to_dict(),
    }
    return raw_df, df, summary


def split_features_target(
    df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42
):
    """Split cleaned dataframe into stratified train and test sets."""
    X = df.drop(columns=["target"])
    y = df["target"]
    return train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
