# LinkedIn Video Script – Project 1: Healthcare – Heart Disease Prediction (Classification)

- **Target Length:** 75 seconds (60–90s)
- **Video Title:** Heart Disease Risk Prediction with Logistic Regression & SVM | Growfinix ML Internship (Project 1)
- **Video Description:** Building an end-to-end binary classification pipeline on the UCI Cleveland Heart Disease dataset (303 patient records) using Scikit-learn, achieving 86.89% accuracy, 92.86% recall, and 0.9513 ROC-AUC. *Educational ML project only — not a medical diagnostic tool.*
- **Visual Theme:** Dark navy tech theme (`#0F172A`), teal (`#2A9D8F`) and coral (`#E76F51`) accents, clean monospace code cards, crisp Matplotlib/Seaborn charts.
- **Copyright-Safe Music Suggestions:**
  - *YouTube Audio Library*: "Tech Talk" / "Future Horizon" (Ambient Electronic, ~15% volume under narration)
  - *Pixabay Music (Royalty-Free)*: "Inspiring Corporate Technology" or "Digital Innovation Loop"

---

## Scene-by-Scene Storyboard & Narration Script

| Time | Scene | Visual / Screen Recording | Text Overlay | Narration Script |
| :--- | :--- | :--- | :--- | :--- |
| **0:00–0:08** | **Title & Hook** | Animated dark-tech title card with ECG pulse graphic + GitHub repo header | `Project 1: Heart Disease Prediction` / `Healthcare Classification` | "Can classic machine learning help flag cardiovascular risk patterns from routine health metrics? For Project 1 of my Growfinix ML Internship, I built a heart disease risk classifier." |
| **0:08–0:18** | **Real-World Problem** | Split screen showing anonymized clinical features (`age`, `trestbps`, `chol`, `thalach`, `cp`) + disclaimer badge | `Educational ML Model Only` / `Not a Medical Diagnostic Tool` | "Early screening saves lives—but clinical tabular data often contains missing values and vastly different feature scales. Note that this is strictly an educational model, not a diagnostic tool." |
| **0:18–0:30** | **Dataset & Tech Stack** | Show `processed.cleveland.data` head & `eda_health_parameters.png` | `UCI Cleveland Dataset (303 rows)` / `Python • Pandas • Scikit-learn` | "Using the public UCI Cleveland dataset of 303 anonymized patients, I handled missing values in `ca` and `thal`, binarized the diagnosis target, and explored key vitals using Pandas and Seaborn." |
| **0:30–0:44** | **Code & Workflow** | VS Code / Jupyter view of `Pipeline([SimpleImputer, StandardScaler, Model])` | `Zero-Leakage Pipeline` / `StandardScaler + LogReg vs. SVM` | "Because Logistic Regression and SVM rely on feature distances, I wrapped median imputation and `StandardScaler` inside a leak-free Scikit-learn pipeline before training both models on an 80/20 stratified split." |
| **0:44–1:00** | **Results & Visuals** | Zoom into `model_comparison_eval.png` and `feature_importance.png` | `LogReg: 86.89% Acc | 92.86% Recall | 0.9513 ROC-AUC` | "On the test set, Logistic Regression achieved 86.89% accuracy, 92.86% recall—catching 26 of 28 positive cases—and a 0.9513 ROC-AUC, slightly edging out RBF SVM. Feature analysis highlighted major vessels (`ca`), thalassemia (`thal`), and chest pain type as top predictors." |
| **1:00–1:15** | **Outcome & Closing** | Show `models/best_heart_disease_model.joblib` + Growfinix Closing Screen (`Akshith J | github.com/akshith4578-cpu`) | `Growfinix ML Internship • Month 1` / `github.com/akshith4578-cpu` | "Finally, I exported the trained pipeline with Joblib for reproducible inference. Check out the full notebook and code in my Growfinix GitHub portfolio—link in the comments!" |

---

## Recording & Editing Instructions (OBS Studio + CapCut)
1. **OBS Studio Setup**: Set Canvas/Output to `1920x1080` at `30 fps` (or `60 fps`). Open `Project-1-Heart-Disease-Prediction/notebook.ipynb` in VS Code (Dark Modern theme, 16pt font) and record scrolling cleanly through cells + `results/` PNGs.
2. **CapCut Assembly**:
   - Import the generated PNGs (`eda_target_and_age.png`, `eda_health_parameters.png`, `model_comparison_eval.png`, `feature_importance.png`) and your OBS screen capture.
   - Add smooth `0.3s` cross-dissolve transitions between scenes.
   - Drop background track at `-20 dB` (`~12–15%` volume) so voiceover stays crisp.
   - Export as `1080p MP4 (H.264)`.

---

## LinkedIn Post Caption

```text
🩺 Project 1/5 Complete — Heart Disease Risk Prediction (Growfinix ML Internship)

Excited to share the first project from Month 1 of my Machine Learning internship at Growfinix!

In this project, I built an end-to-end binary classification pipeline using the public UCI Cleveland Heart Disease dataset (303 patient records):
🔹 Data Cleaning & Imputation: Handled '?' missing markers in `ca` and `thal` using median imputation inside a leak-free Scikit-learn Pipeline.
🔹 Feature Scaling: Applied `StandardScaler` so distance- and margin-based models treat clinical vitals fairly.
🔹 Model Comparison: Trained and compared Logistic Regression vs. Calibrated RBF SVM.

📊 Verified Test Results:
• Logistic Regression: 86.89% Accuracy | 92.86% Recall | 86.67% F1 | 0.9513 ROC-AUC
• SVM (RBF Kernel): 86.89% Accuracy | 92.86% Recall | 86.67% F1 | 0.9437 ROC-AUC

⚠️ Educational Disclaimer: This model is strictly for educational ML practice and is NOT a medical diagnostic tool.

🔗 Explore the full notebook, Python modules, and charts on GitHub:
https://github.com/akshith4578-cpu/Growfinix-ML-Predictive-Analytics

#MachineLearning #DataScience #Python #ScikitLearn #HealthcareAI #PredictiveAnalytics #Growfinix #MLInternship #PortfolioProject
```
