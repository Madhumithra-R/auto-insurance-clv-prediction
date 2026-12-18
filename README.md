# Auto Insurance Customer Lifetime Value Prediction

An end-to-end machine learning pipeline: exploratory data analysis, feature engineering, model training, and a Flask REST API that serves predictions.

## Problem
Predict a customer's **Customer Lifetime Value (CLV)** from policy, vehicle and demographic data, so an insurer can identify high-value customers.

## Dataset
Auto Insurance customer data: 9,134 rows, 24 columns, no missing values, no duplicates.

## Project structure
```
.
├── AutoInsurance.csv        # dataset
├── MLPipeline.ipynb         # EDA + feature engineering + training (notebook)
├── train.py                 # training script, saves model artifacts
├── evaluate.py              # metrics and evaluation plots
├── tune.py                  # RandomForest vs XGBoost with hyperparameter tuning
├── sample_request.json      # example API request
├── images/                  # evaluation plots
├── app.py                   # Flask API
├── requirements.txt
└── README.md
```

## 1. Exploratory Data Analysis
- CLV is strongly right-skewed (skew = 3.03), so the model predicts `log(1 + CLV)`.
- `Monthly Premium Auto` has the strongest correlation with CLV (0.40), followed by `Total Claim Amount` (0.23).
- About 25% of customers have `Income = 0`.
- Average CLV rises with coverage level: Basic (~7,190), Extended (~8,790), Premium (~10,896).

## 2. Feature engineering and model training
Engineered features:
- `Income_Zero`: flag for zero income
- `Claim_per_Premium`: total claim amount / monthly premium
- `Policy_Age_Years`: months since policy inception / 12
- `Premium_Squared`: polynomial term of monthly premium

Other steps: one-hot encoding of categorical columns, 80/20 train/test split, `StandardScaler`, log-transformed target.

| Model | RMSE | R² |
|---|---|---|
| Linear Regression | ~6,777 | 0.265 |
| Random Forest | ~4,054 | 0.910 |

RMSE is reported in original CLV units; R² is computed on the log-transformed target. Random Forest is the best model, because the relationship between features and CLV is non-linear.

## 3. Model tuning
`tune.py` compares tuned Random Forest and XGBoost (`RandomizedSearchCV`, 10 iterations, 3-fold CV):

| Model | RMSE | R2 (log) |
|---|---|---|
| Random Forest (tuned) | ~4,045 | 0.911 |
| XGBoost (tuned) | ~4,150 | 0.908 |

Tuning gave only a small gain over the default Random Forest (0.910), so the model is already near what these features can explain. XGBoost trains about 7x faster for similar accuracy.

## 4. Prediction API
Run locally:
```bash
pip install -r requirements.txt
python train.py      # trains, saves best_model.joblib, scaler.joblib, feature_columns.joblib
python app.py        # API on http://127.0.0.1:5000
```

`POST /predict` accepts raw customer fields (see `sample_request.json`):
```bash
curl -X POST http://127.0.0.1:5000/predict \
  -H "Content-Type: application/json" \
  -d @sample_request.json
```
Response:
```json
{"predicted_clv": 2744.76}
```
Missing fields, non-numeric values and a zero premium return HTTP 400 with a clear message. `GET /` lists the required fields. A pre-encoded `{"features": [...]}` array is also supported.

**Live demo:** _add your Render URL here after deployment_

## Tech stack
Python, pandas, NumPy, scikit-learn, Matplotlib, Seaborn, Flask, joblib

## Future improvements
- Add automated API tests
- Deploy the API (Render / Railway) with Docker
