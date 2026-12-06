# Project 5: Energy – Power Consumption Forecasting (Time Series)

## Objective
Analyze **5 years** (`2013–2017`) of daily electricity consumption data, model trends and weekly/annual seasonality, evaluate **ARIMA** vs. **Seasonal ARIMA (SARIMA)** on a chronological 30-day holdout month, and forecast upcoming monthly electricity demand.

## Dataset
- **Source**: Open Power System Data (OPSD) — Germany Daily Electricity Time Series (`opsd_germany_daily.csv`)
- **Analysis Span**: `2013-01-01` to `2017-12-31` (`1,826` daily records)
- **Summary Statistics**: Mean `1,360.04` GWh/day (Min: `902.86`, Max: `1,682.00` GWh/day)
- **Stationarity (ADF Test)**: Statistic `-4.3941`, `p = 0.000304`

## Tech Stack
- Python, Pandas, NumPy, Matplotlib, Seaborn
- Statsmodels (`adfuller`, `seasonal_decompose`, `ARIMA`, `SARIMAX`)
- Scikit-learn (`mean_absolute_error`, `root_mean_squared_error`, `mean_absolute_percentage_error`)
- Joblib

## Chronological Holdout Evaluation (Final 30 Days: Dec 2–31, 2017)

| Model | MAE (GWh) | RMSE (GWh) | MAPE (%) |
| :--- | :---: | :---: | :---: |
| ARIMA(2,1,2) | 171.28 | 191.32 | 12.81% |
| **SARIMA(1,1,1)x(1,1,1,7)** | **109.46** | **175.04** | **8.74%** |

- **Best Model**: **SARIMA(1,1,1)x(1,1,1,7)** (saved to `models/best_power_forecast_model.pkl`), cutting MAE by **36.1%** compared to non-seasonal ARIMA by capturing the sharp weekday-vs-weekend electricity demand cycle (`s = 7`).
- **Next 30-Day Forecast**: Generated `2018-01-01` to `2018-01-30` (`mean = 1,310.92` GWh/day) with 95% confidence intervals in `results/future_30day_forecast.csv`.

## Trend & Seasonality Insights
1. **Weekly Cycle**: Weekday commercial and industrial loads are ~200+ GWh higher than Saturday/Sunday troughs.
2. **Annual Cycle**: Consumption peaks in winter months (Dec–Feb) and dips during warmer summer months (Jun–Aug).
3. **Holiday Effect**: Noticeable late-December holiday dip explains why chronological December testing is a rigorous stress test.

## Visualizations

| 5-Year Time-Series EDA | Seasonal Decomposition | Actual vs. Predicted & 30-Day Forecast |
| :---: | :---: | :---: |
| ![Time Series EDA](results/eda_time_series_overview.png) | ![Seasonal Decomposition](results/eda_decomposition.png) | ![Forecasts](results/actual_vs_predicted_and_forecast.png) |

## How to Run
```bash
cd Project-5-Power-Consumption-Forecasting
python src/train_and_forecast.py
```
Or open and execute `notebook.ipynb`.
