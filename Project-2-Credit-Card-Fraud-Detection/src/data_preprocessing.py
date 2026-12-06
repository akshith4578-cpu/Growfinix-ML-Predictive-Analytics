"""
Data loading, synthetic benchmark generation (matching ULB PCA schema),
cleaning, and stratified train/test splitting for Project 2:
Finance - Credit Card Fraud Detection (Imbalanced Data).

Privacy Note: Uses anonymized PCA-style features with zero real customer
or financial information.
"""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


def generate_synthetic_fraud_dataset(
    output_path: Path, n_samples: int = 30000, fraud_ratio: float = 0.0045, random_state: int = 42
) -> pd.DataFrame:
    """
    Generate a reproducible anonymized PCA-style credit card transaction dataset
    matching the Time, V1..V28, Amount, Class schema with severe class imbalance.
    """
    rng = np.random.default_rng(random_state)
    n_fraud = int(n_samples * fraud_ratio)
    n_legit = n_samples - n_fraud

    # Legitimate transactions
    legit_time = np.sort(rng.uniform(0, 172800, size=n_legit))
    legit_v = rng.normal(0.0, 1.0, size=(n_legit, 28))
    legit_amount = np.round(np.exp(rng.normal(3.1, 1.15, size=n_legit)), 2)
    legit_amount = np.clip(legit_amount, 0.5, 4500.0)

    # Fraudulent transactions with realistic anomalies across key PCA axes + overlap
    fraud_time = np.sort(rng.uniform(0, 172800, size=n_fraud))
    fraud_v = rng.normal(0.0, 1.25, size=(n_fraud, 28))
    # Shift informative latent PCA components (e.g., V4, V10, V12, V14, V17)
    fraud_v[:, 3] += rng.normal(2.2, 0.9, size=n_fraud)   # V4
    fraud_v[:, 9] -= rng.normal(2.5, 1.0, size=n_fraud)   # V10
    fraud_v[:, 11] -= rng.normal(2.8, 1.1, size=n_fraud)  # V12
    fraud_v[:, 13] -= rng.normal(3.1, 1.1, size=n_fraud)  # V14
    fraud_v[:, 16] -= rng.normal(2.3, 1.0, size=n_fraud)  # V17
    fraud_amount = np.round(np.exp(rng.normal(3.8, 1.35, size=n_fraud)), 2)
    fraud_amount = np.clip(fraud_amount, 1.0, 5000.0)

    v_cols = [f"V{i}" for i in range(1, 29)]
    df_legit = pd.DataFrame(legit_v, columns=v_cols)
    df_legit.insert(0, "Time", np.round(legit_time, 1))
    df_legit["Amount"] = legit_amount
    df_legit["Class"] = 0

    df_fraud = pd.DataFrame(fraud_v, columns=v_cols)
    df_fraud.insert(0, "Time", np.round(fraud_time, 1))
    df_fraud["Amount"] = fraud_amount
    df_fraud["Class"] = 1

    df = pd.concat([df_legit, df_fraud], ignore_index=True)
    df = df.sort_values("Time").reset_index(drop=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return df


def load_fraud_data(dataset_dir: Path) -> tuple[pd.DataFrame, str]:
    """
    Load full Kaggle creditcard.csv if present in dataset_dir, otherwise
    load or generate creditcard_fraud_sample.csv.
    """
    full_path = dataset_dir / "creditcard.csv"
    sample_path = dataset_dir / "creditcard_fraud_sample.csv"

    if full_path.exists():
        df = pd.read_csv(full_path)
        source = "Kaggle creditcard.csv"
    elif sample_path.exists():
        df = pd.read_csv(sample_path)
        source = "creditcard_fraud_sample.csv"
    else:
        df = generate_synthetic_fraud_dataset(sample_path)
        source = "creditcard_fraud_sample.csv (generated)"

    # Basic cleaning: remove duplicate transactions if any and handle missing values
    df = df.drop_duplicates().dropna().reset_index(drop=True)
    df["Class"] = df["Class"].astype(int)
    return df, source


def split_fraud_data(df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42):
    """Create stratified train/test splits preserving the exact fraud imbalance ratio."""
    X = df.drop(columns=["Class"])
    y = df["Class"]
    return train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
