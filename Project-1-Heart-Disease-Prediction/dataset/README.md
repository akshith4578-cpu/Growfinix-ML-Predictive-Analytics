# Heart Disease Dataset (UCI Cleveland)

- **Source**: UCI Machine Learning Repository — Heart Disease Dataset (Cleveland subset)
- **URL**: `https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data`
- **Samples**: 303 patient records (anonymized, no personal identifiers)
- **Missing Values**: Contains `?` entries in `ca` (4 rows) and `thal` (2 rows), handled during data cleaning.
- **Target Variable**: Original values `0` (no heart disease) and `1, 2, 3, 4` (heart disease presence), binarized into `target` (`0` = Low Risk / No Disease, `1` = Heart Disease Present).

## Feature Dictionary

| Feature | Description |
|---|---|
| `age` | Age in years |
| `sex` | Biological sex (`1` = male, `0` = female) |
| `cp` | Chest pain type (`1`: typical angina, `2`: atypical angina, `3`: non-anginal pain, `4`: asymptomatic) |
| `trestbps` | Resting blood pressure (mm Hg on admission) |
| `chol` | Serum cholesterol (mg/dl) |
| `fbs` | Fasting blood sugar > 120 mg/dl (`1` = true, `0` = false) |
| `restecg` | Resting electrocardiographic results (`0`, `1`, `2`) |
| `thalach` | Maximum heart rate achieved |
| `exang` | Exercise induced angina (`1` = yes, `0` = no) |
| `oldpeak` | ST depression induced by exercise relative to rest |
| `slope` | Slope of the peak exercise ST segment (`1`, `2`, `3`) |
| `ca` | Number of major vessels (`0–3`) colored by fluoroscopy |
| `thal` | Thalassemia (`3` = normal, `6` = fixed defect, `7` = reversible defect) |
| `target` | Diagnosis (`0` = No Disease, `1` = Heart Disease Present) |

> **Educational Disclaimer**: This dataset is used strictly for educational machine learning practice. Models trained on this data are **not** medical diagnostic tools.
