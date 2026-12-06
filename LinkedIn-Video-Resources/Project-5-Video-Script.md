# LinkedIn Video Script – Project 5: Energy – Power Consumption Forecasting (Time Series)

- **Target Length:** 75 seconds (60–90s)
- **Video Title:** 5-Year Electricity Demand Forecasting with ARIMA & SARIMA | Growfinix ML Internship (Project 5)
- **Video Description:** Analyzing 5 years (1,826 days) of Open Power System Data electricity consumption, decomposing weekly and annual seasonality, comparing ARIMA vs. Seasonal ARIMA (SARIMA), and forecasting the next 30 days with 8.74% MAPE.
- **Visual Theme:** Dark energy-grid theme (`#0F172A`), electric cyan (`#2A9D8F`) & high-voltage coral (`#E63946`), clean time-series line plots.
- **Copyright-Safe Music Suggestions:**
  - *YouTube Audio Library*: "Electric Grid" / "Clean Ambient Synth"
  - *Pixabay Music*: "Future Energy Technology" (Royalty-Free)

---

## Scene-by-Scene Storyboard & Narration Script

| Time | Scene | Visual / Screen Recording | Text Overlay | Narration Script |
| :--- | :--- | :--- | :--- | :--- |
| **0:00–0:09** | **Title & Hook** | Title card with power grid pulse + 5-year consumption sparkline | `Project 5: Power Consumption Forecasting` / `Time-Series Analytics with ARIMA` | "How do power grids anticipate next month's electricity demand to avoid blackouts or wasted generation? For Project 5 of my Growfinix ML Internship, I built a time-series forecaster." |
| **0:09–0:23** | **Dataset & Seasonality EDA** | Show `eda_time_series_overview.png` and `eda_decomposition.png` | `5 Years (1,826 Days) • OPSD Germany` / `Weekly & Annual Seasonality` | "Analyzing 5 years—1,826 daily readings—from Open Power System Data revealed two powerful cycles: winter demand peaks in December–February, and sharp weekend drops every Saturday and Sunday." |
| **0:23–0:38** | **Chronological Split & SARIMA** | Show `train_and_forecast.py`: ADF stationarity test (`p=0.0003`), chronological split, `ARIMA(2,1,2)` vs `SARIMA(1,1,1)x(1,1,1,7)` | `Chronological Split (No Shuffle!)` / `ARIMA vs. Weekly SARIMA (s=7)` | "To prevent look-ahead leakage, I split chronologically—training on 1,796 days and holding out the final 30 days. I then compared standard ARIMA against Seasonal ARIMA with a 7-day weekly period." |
| **0:38–0:59** | **Actual vs Predicted & Forecast** | Zoom into `actual_vs_predicted_and_forecast.png` | `SARIMA: 109.46 GWh MAE | 8.74% MAPE` / `36.1% Error Reduction vs. ARIMA` | "Capturing weekly seasonality made a huge difference: SARIMA cut Mean Absolute Error by 36%—from 171 down to 109.5 GWh—reaching 8.74% MAPE on the December holdout, and generated a 30-day forward forecast with 95% confidence bands." |
| **0:59–1:15** | **Outcome & Closing** | Show `future_30day_forecast.csv` + Growfinix Closing Screen | `Growfinix ML Internship • Month 1 Complete!` / `github.com/akshith4578-cpu` | "That wraps up all 5 Month-1 projects in my Growfinix ML Internship! Explore every notebook, trained model, and chart in my GitHub portfolio—link below." |

---

## Recording & Editing Instructions (OBS Studio + CapCut)
1. **OBS Studio**: Record `Project-5-Power-Consumption-Forecasting/notebook.ipynb` scrolling through the decomposition plot, metrics table, and final 2-panel forecast plot.
2. **CapCut**: Zoom slightly onto the 95% confidence band in the 30-day forecast panel, keep background track at `-20 dB`, export `1080p MP4`.

---

## LinkedIn Post Caption

```text
⚡ Project 5/5 Complete — Power Consumption Forecasting with ARIMA & SARIMA (Growfinix ML Internship)

Wrapping up Month 1 of my Machine Learning Internship at Growfinix with Time-Series Forecasting!

I analyzed 5 years (1,826 daily records, 2013–2017) of Open Power System Data (OPSD) electricity consumption to forecast the upcoming month's power demand:

🔹 Time-Series Preprocessing & EDA: Enforced continuous daily frequency (`D`), verified stationarity (`ADF p = 0.0003`), and decomposed yearly winter/summer cycles plus sharp weekday-vs-weekend troughs.
🔹 Chronological Validation: Split strictly by time (1,796 train days -> 30-day December holdout month).
🔹 Model Comparison: Standard `ARIMA(2,1,2)` vs. Weekly `SARIMA(1,1,1)x(1,1,1,7)`.

📊 Verified 30-Day Holdout Results:
• ARIMA(2,1,2): 171.28 GWh MAE | 191.32 GWh RMSE | 12.81% MAPE
• SARIMA(1,1,1)x(1,1,1,7): 109.46 GWh MAE | 175.04 GWh RMSE | 8.74% MAPE (36.1% MAE reduction!)

Finally, I refitted SARIMA on the full 5-year series to export a 30-day ahead forecast with 95% confidence intervals.

🔗 Explore all 5 projects in my Growfinix GitHub repository:
https://github.com/akshith4578-cpu/Growfinix-ML-Predictive-Analytics

#TimeSeries #Forecasting #ARIMA #SARIMA #EnergyAnalytics #MachineLearning #DataScience #Python #Statsmodels #Growfinix
```
