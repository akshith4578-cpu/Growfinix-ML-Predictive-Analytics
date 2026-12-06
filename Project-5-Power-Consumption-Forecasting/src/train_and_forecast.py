"""
End-to-end Time Series EDA, Decomposition, ARIMA & Seasonal ARIMA (SARIMAX)
training, evaluation (MAE, RMSE, MAPE), and 30-day future forecasting
for Project 5: Energy - Power Consumption Forecasting.
"""

import json
from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, root_mean_squared_error
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import adfuller

from data_preprocessing import chronological_split, load_and_prepare_series

sns.set_theme(style="whitegrid")


def generate_time_series_eda(series: pd.Series, results_dir: Path) -> None:
    """Visualize 5-year consumption series, rolling trend, weekly/monthly patterns, and decomposition."""
    results_dir.mkdir(parents=True, exist_ok=True)

    df_plot = pd.DataFrame({"Consumption": series})
    df_plot["Rolling30"] = df_plot["Consumption"].rolling(30).mean()
    df_plot["DayOfWeek"] = df_plot.index.day_name()
    df_plot["Month"] = df_plot.index.month

    fig, axes = plt.subplots(2, 2, figsize=(15, 9))

    # Full 5-year daily consumption + 30-day rolling mean
    axes[0, 0].plot(df_plot.index, df_plot["Consumption"], color="#457b9d", alpha=0.55, lw=0.9, label="Daily Consumption")
    axes[0, 0].plot(df_plot.index, df_plot["Rolling30"], color="#e63946", lw=2.0, label="30-Day Rolling Mean")
    axes[0, 0].set_title("Daily Electricity Consumption (Last 5 Years)", fontsize=12, fontweight="bold")
    axes[0, 0].set_ylabel("Consumption (GWh)")
    axes[0, 0].legend()

    # Weekly Seasonality
    day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    sns.boxplot(
        data=df_plot,
        x="DayOfWeek",
        y="Consumption",
        order=day_order,
        hue="DayOfWeek",
        palette="Set2",
        legend=False,
        ax=axes[0, 1],
    )
    axes[0, 1].set_title("Weekly Seasonality (Weekday vs. Weekend Demand)", fontsize=12, fontweight="bold")
    axes[0, 1].tick_params(axis="x", rotation=25)
    axes[0, 1].set_xlabel("")
    axes[0, 1].set_ylabel("Consumption (GWh)")

    # Monthly / Yearly Seasonality
    sns.boxplot(
        data=df_plot,
        x="Month",
        y="Consumption",
        hue="Month",
        palette="coolwarm",
        legend=False,
        ax=axes[1, 0],
    )
    axes[1, 0].set_title("Yearly Seasonality by Month (Winter Peak vs. Summer Dip)", fontsize=12, fontweight="bold")
    axes[1, 0].set_xlabel("Month (1 = Jan, 12 = Dec)")
    axes[1, 0].set_ylabel("Consumption (GWh)")

    # Distribution histogram
    sns.histplot(df_plot["Consumption"], bins=30, kde=True, color="#2a9d8f", ax=axes[1, 1])
    axes[1, 1].set_title("Daily Consumption Distribution", fontsize=12, fontweight="bold")
    axes[1, 1].set_xlabel("Consumption (GWh)")

    plt.tight_layout()
    plt.savefig(results_dir / "eda_time_series_overview.png", dpi=150)
    plt.close()

    # Seasonal Decomposition (annual period=365)
    decomp = seasonal_decompose(series, model="additive", period=365)
    fig = decomp.plot()
    fig.set_size_inches(13, 8.5)
    fig.suptitle("Additive Seasonal Decomposition (Period = 365 Days)", fontsize=13.5, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(results_dir / "eda_decomposition.png", dpi=150, bbox_inches="tight")
    plt.close()


def evaluate_forecast(name: str, y_true: pd.Series, y_pred: pd.Series) -> dict:
    """Compute MAE, RMSE, and MAPE for time-series predictions."""
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(root_mean_squared_error(y_true, y_pred))
    mape = float(mean_absolute_percentage_error(y_true, y_pred) * 100)
    return {
        "model": name,
        "mae": round(mae, 2),
        "rmse": round(rmse, 2),
        "mape_percent": round(mape, 2),
    }


def plot_forecasts(
    train: pd.Series,
    test: pd.Series,
    arima_pred: pd.Series,
    sarima_pred: pd.Series,
    future_mean: pd.Series,
    future_ci: pd.DataFrame,
    results_dir: Path,
) -> None:
    """Plot chronological holdout comparison and next-month 30-day future forecast."""
    fig, axes = plt.subplots(2, 1, figsize=(14, 9.5))

    # Top panel: Holdout Test Month (Actual vs ARIMA vs SARIMA)
    recent_train = train.iloc[-60:]
    axes[0].plot(recent_train.index, recent_train.values, color="#6c757d", lw=1.4, label="Recent Training Data (60d)")
    axes[0].plot(test.index, test.values, color="black", lw=2.2, marker="o", markersize=3.5, label="Actual Test Consumption (30d)")
    axes[0].plot(test.index, arima_pred.values, color="#457b9d", lw=2.0, linestyle="--", label="ARIMA(2,1,2)")
    axes[0].plot(test.index, sarima_pred.values, color="#e63946", lw=2.2, label="Seasonal ARIMA (1,1,1)x(1,1,1,7)")
    axes[0].set_title("Chronological Holdout Validation: Actual vs. Predicted Daily Consumption", fontsize=12.5, fontweight="bold")
    axes[0].set_ylabel("Consumption (GWh)")
    axes[0].legend(loc="lower left")

    # Bottom panel: 30-Day Future Forecast with 95% Confidence Interval
    recent_full = pd.concat([train.iloc[-60:], test])
    axes[1].plot(recent_full.index, recent_full.values, color="#1d3557", lw=1.8, label="Historical Consumption (Last 90d)")
    axes[1].plot(future_mean.index, future_mean.values, color="#2a9d8f", lw=2.4, marker="o", markersize=3.5, label="30-Day Future Forecast")
    axes[1].fill_between(
        future_ci.index,
        future_ci.iloc[:, 0],
        future_ci.iloc[:, 1],
        color="#2a9d8f",
        alpha=0.22,
        label="95% Confidence Interval",
    )
    axes[1].set_title("Upcoming Month (30-Day) Power Demand Forecast", fontsize=12.5, fontweight="bold")
    axes[1].set_xlabel("Date")
    axes[1].set_ylabel("Consumption (GWh)")
    axes[1].legend(loc="lower left")

    plt.tight_layout()
    plt.savefig(results_dir / "actual_vs_predicted_and_forecast.png", dpi=150)
    plt.close()


def main() -> None:
    project_dir = Path(__file__).resolve().parent.parent
    dataset_dir = project_dir / "dataset"
    models_dir = project_dir / "models"
    results_dir = project_dir / "results"
    models_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("PROJECT 5: ENERGY - POWER CONSUMPTION FORECASTING (ARIMA)")
    print("=" * 70)

    series, _, summary = load_and_prepare_series(dataset_dir, years=5)
    print("Time-Series Summary:", json.dumps(summary, indent=2))

    # Stationarity check via Augmented Dickey-Fuller test
    adf_stat, adf_pvalue, *_ = adfuller(series, result_object=False)
    print(f"ADF Test -> Statistic: {adf_stat:.4f}, p-value: {adf_pvalue:.4e}")

    generate_time_series_eda(series, results_dir)

    # Chronological 30-day holdout split
    train, test = chronological_split(series, test_days=30)
    print(f"Train Period: {train.index.min().date()} to {train.index.max().date()} ({len(train)} days)")
    print(f"Test Period : {test.index.min().date()} to {test.index.max().date()} ({len(test)} days)")

    # 1. Baseline ARIMA(2, 1, 2)
    arima_fit = ARIMA(train, order=(2, 1, 2)).fit()
    arima_pred = arima_fit.forecast(steps=len(test))
    arima_pred.index = test.index

    # 2. Weekly-Seasonal ARIMA / SARIMAX(1, 1, 1) x (1, 1, 1, 7)
    sarima_fit = SARIMAX(
        train,
        order=(1, 1, 1),
        seasonal_order=(1, 1, 1, 7),
    ).fit(disp=False, maxiter=200, low_memory=True)
    sarima_pred = sarima_fit.forecast(steps=len(test))
    sarima_pred.index = test.index

    eval_arima = evaluate_forecast("ARIMA(2,1,2)", test, arima_pred)
    eval_sarima = evaluate_forecast("SARIMA(1,1,1)x(1,1,1,7)", test, sarima_pred)
    eval_results = [eval_arima, eval_sarima]

    best_eval = min(eval_results, key=lambda r: r["rmse"])

    # Refit winning architecture on the full 5-year series for next-month forecast
    if best_eval["model"].startswith("SARIMA"):
        final_model = SARIMAX(
            series,
            order=(1, 1, 1),
            seasonal_order=(1, 1, 1, 7),
        ).fit(disp=False, maxiter=200, low_memory=True)
    else:
        final_model = ARIMA(series, order=(2, 1, 2)).fit()

    forecast_obj = final_model.get_forecast(steps=30)
    future_mean = forecast_obj.predicted_mean
    future_ci = forecast_obj.conf_int(alpha=0.05)

    plot_forecasts(train, test, arima_pred, sarima_pred, future_mean, future_ci, results_dir)

    # Save forecast CSV & trained model
    forecast_df = pd.DataFrame(
        {
            "Date": future_mean.index.strftime("%Y-%m-%d"),
            "Forecast_Consumption_GWh": np.round(future_mean.values, 2),
            "Lower_95_CI": np.round(future_ci.iloc[:, 0].values, 2),
            "Upper_95_CI": np.round(future_ci.iloc[:, 1].values, 2),
        }
    )
    forecast_df.to_csv(results_dir / "future_30day_forecast.csv", index=False)

    holdout_df = pd.DataFrame(
        {
            "Date": test.index.strftime("%Y-%m-%d"),
            "Actual_GWh": np.round(test.values, 2),
            "ARIMA_Pred_GWh": np.round(arima_pred.values, 2),
            "SARIMA_Pred_GWh": np.round(sarima_pred.values, 2),
        }
    )
    holdout_df.to_csv(results_dir / "holdout_predictions.csv", index=False)

    final_model.save(str(models_dir / "best_power_forecast_model.pkl"))
    joblib.dump(
        {
            "model_name": best_eval["model"],
            "order": (1, 1, 1) if best_eval["model"].startswith("SARIMA") else (2, 1, 2),
            "seasonal_order": (1, 1, 1, 7) if best_eval["model"].startswith("SARIMA") else None,
            "last_date": str(series.index.max().date()),
        },
        models_dir / "model_metadata.joblib",
    )

    report = {
        "summary": summary,
        "adf_statistic": round(float(adf_stat), 4),
        "adf_pvalue": float(adf_pvalue),
        "train_days": int(len(train)),
        "test_days": int(len(test)),
        "best_model": best_eval["model"],
        "models": eval_results,
        "next_30day_mean_forecast_gwh": round(float(future_mean.mean()), 2),
    }
    with open(results_dir / "evaluation_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\nChronological Holdout Evaluation (30 Days):")
    print(pd.DataFrame(eval_results).to_string(index=False))
    print(f"\nBest Model: {best_eval['model']} (saved to models/best_power_forecast_model.pkl)")


if __name__ == "__main__":
    main()
