"""
Time-series loading, 5-year filtering, datetime formatting, missing-value
handling, and chronological train/test splitting for Project 5:
Energy - Power Consumption Forecasting.
"""

from pathlib import Path
import urllib.request
import pandas as pd

OPSD_URL = "https://raw.githubusercontent.com/jenfly/opsd/master/opsd_germany_daily.csv"


def load_and_prepare_series(
    dataset_dir: Path, years: int = 5
) -> tuple[pd.Series, pd.DataFrame, dict]:
    """
    Load opsd_germany_daily.csv, format DateTimeIndex with daily frequency ('D'),
    filter the last `years` years, and handle any missing values cleanly.
    """
    csv_path = dataset_dir / "opsd_germany_daily.csv"
    if not csv_path.exists():
        dataset_dir.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(OPSD_URL, csv_path)

    df = pd.read_csv(csv_path)
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date").drop_duplicates(subset=["Date"]).set_index("Date")

    # Filter to the most recent `years` years of electricity consumption
    end_date = df.index.max()
    start_date = end_date - pd.DateOffset(years=years) + pd.Timedelta(days=1)
    df_recent = df.loc[start_date:end_date].copy()

    # Enforce continuous daily calendar frequency and check/interpolate any missing timestamps
    df_recent = df_recent.asfreq("D")
    missing_consumption_before = int(df_recent["Consumption"].isna().sum())
    if missing_consumption_before > 0:
        df_recent["Consumption"] = df_recent["Consumption"].interpolate(method="time")

    series = df_recent["Consumption"].astype(float)

    summary = {
        "start_date": str(series.index.min().date()),
        "end_date": str(series.index.max().date()),
        "total_days": int(len(series)),
        "missing_consumption_before": missing_consumption_before,
        "missing_consumption_after": int(series.isna().sum()),
        "mean_gwh": round(float(series.mean()), 2),
        "min_gwh": round(float(series.min()), 2),
        "max_gwh": round(float(series.max()), 2),
    }
    return series, df_recent, summary


def chronological_split(series: pd.Series, test_days: int = 30) -> tuple[pd.Series, pd.Series]:
    """Split time series chronologically into train and final `test_days` holdout month."""
    train = series.iloc[:-test_days].copy()
    test = series.iloc[-test_days:].copy()
    return train, test
