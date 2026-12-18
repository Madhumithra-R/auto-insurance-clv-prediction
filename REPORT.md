# Final Evaluation Report: Auto Insurance CLV Prediction

## 1. Problem Statement
Predict each customer's **Customer Lifetime Value (CLV)**, the total value a customer is expected to bring to the insurer. Knowing CLV helps decide which customers to retain, upsell, or target with renewal offers. This is a supervised **regression** problem.

## 2. Data Description
- **Source:** Auto Insurance customer dataset (CSV)
- **Size:** 9,134 rows, 24 columns
- **Quality:** no missing values, no duplicate rows
- **Target:** `Customer Lifetime Value` (right-skewed, skew = 3.03)
- **Features:** numeric (Income, Monthly Premium Auto, Total Claim Amount, Months Since Last Claim, Months Since Policy Inception, Number of Policies, Number of Open Complaints) and categorical (State, Coverage, Education, EmploymentStatus, Gender, Location Code, Marital Status, Policy Type, Policy, Renew Offer Type, Sales Channel, Vehicle Class, Vehicle Size, Response)

## 3. Methodology
- **Cleaning:** dropped `Customer` (ID) and `Effective To Date` (not predictive); one-hot encoded categorical columns.
- **Feature engineering:** `Income_Zero`, `Claim_per_Premium`, `Policy_Age_Years`, `Premium_Squared`.
- **Target transform:** modelled `log(1 + CLV)` because CLV is heavily skewed; predictions are converted back with `expm1`.
- **Split and scaling:** 80/20 train/test split (`random_state=42`); `StandardScaler` fitted on the training set only.
- **Models tried:** Linear Regression (baseline) and Random Forest (50 trees).
- **Metrics:** RMSE and MAE (original CLV units), R2 on log and original scale, 5-fold cross-validated R2.

## 4. Results
| Model             |   RMSE |    MAE |   R2 (log scale) |   R2 (original scale) | 5-fold CV R2    |
|:------------------|-------:|-------:|-----------------:|----------------------:|:----------------|
| Linear Regression | 6777.5 | 3626.8 |            0.265 |                 0.109 | 0.256 +/- 0.021 |
| Random Forest     | 4053.6 | 1387.5 |            0.91  |                 0.681 | 0.907 +/- 0.008 |

![Model comparison](images/model_comparison.png)
![Actual vs predicted](images/actual_vs_predicted.png)
![Residuals](images/residuals.png)
![Feature importance](images/feature_importance.png)

**Best model: Random Forest.** It cuts RMSE from 6,777.5 to 4,053.6 versus the linear baseline, and its cross-validated R2 is consistent with the test score, so the result is not a lucky split. The linear model cannot capture the non-linear relationships between premium, coverage, vehicle class and CLV.

Top features by importance:
1. `Number of Policies` (0.673)
2. `Premium_Squared` (0.119)
3. `Monthly Premium Auto` (0.111)
4. `Income` (0.012)
5. `Months Since Last Claim` (0.011)

**Key insight:** `Number of Policies` is the most important feature even though its linear correlation with CLV is close to zero. The relationship is non-linear, which is exactly what a tree-based model captures and a linear model misses. Note also that R2 on the original dollar scale (0.681) is lower than on the log scale (0.91), because a few very high-CLV customers produce large absolute errors.

## 5. Deployment
```bash
pip install -r requirements.txt
python train.py      # trains, saves best_model.joblib, scaler.joblib, feature_columns.joblib
python app.py        # API on http://127.0.0.1:5000
```
`GET /features` returns the feature order. `POST /predict` with `{"features": [..54 numbers..]}` returns `{"predicted_clv": ...}`. Invalid input returns HTTP 400.

## 6. Future Work
- Accept raw fields in the API and encode them server-side
- Hyperparameter tuning (GridSearch / RandomizedSearch) and more models (XGBoost, LightGBM)
- Investigate large errors on very high-CLV customers
- Containerize with Docker and deploy (Render / Railway)
- Add input validation schema and automated API tests
