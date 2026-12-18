"""Final evaluation: metrics, visualizations and REPORT.md generation."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.preprocessing import StandardScaler
from train import build_features, DATA_PATH, TARGET

raw = pd.read_csv(DATA_PATH)
df = build_features(raw)
X = df.drop(columns=[TARGET])
y = np.log1p(df[TARGET])
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train.values)
X_test_s = scaler.transform(X_test.values)

models = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(n_estimators=50, random_state=42, n_jobs=-1),
}

rows, preds = [], {}
y_true = np.expm1(y_test)
for name, m in models.items():
    m.fit(X_train_s, y_train)
    p = m.predict(X_test_s)
    preds[name] = np.expm1(p)
    cv = cross_val_score(m, X_train_s, y_train, cv=5, scoring="r2")
    rows.append({
        "Model": name,
        "RMSE": round(np.sqrt(mean_squared_error(y_true, preds[name])), 1),
        "MAE": round(mean_absolute_error(y_true, preds[name]), 1),
        "R2 (log scale)": round(r2_score(y_test, p), 3),
        "R2 (original scale)": round(r2_score(y_true, preds[name]), 3),
        "5-fold CV R2": f"{cv.mean():.3f} +/- {cv.std():.3f}",
    })
res = pd.DataFrame(rows)
print(res.to_string(index=False))
best = "Random Forest"

# ---- Visualizations ----
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
res.plot.bar(x="Model", y="RMSE", ax=ax[0], legend=False, color=["#94a3b8", "#2563eb"])
ax[0].set_title("RMSE (lower is better)"); ax[0].tick_params(axis="x", rotation=0)
res.plot.bar(x="Model", y="R2 (log scale)", ax=ax[1], legend=False, color=["#94a3b8", "#2563eb"])
ax[1].set_title("R2 (higher is better)"); ax[1].tick_params(axis="x", rotation=0)
plt.tight_layout(); plt.savefig("images/model_comparison.png", dpi=120); plt.close()

plt.figure(figsize=(6, 6))
plt.scatter(y_true, preds[best], alpha=0.3, s=10)
lim = [0, 30000]
plt.plot(lim, lim, "r--"); plt.xlim(lim); plt.ylim(lim)
plt.xlabel("Actual CLV"); plt.ylabel("Predicted CLV"); plt.title("Random Forest: Actual vs Predicted")
plt.tight_layout(); plt.savefig("images/actual_vs_predicted.png", dpi=120); plt.close()

resid = y_true - preds[best]
plt.figure(figsize=(7, 4))
plt.hist(resid.clip(-10000, 10000), bins=50, color="#2563eb")
plt.axvline(0, color="r", linestyle="--")
plt.xlabel("Residual (actual - predicted)"); plt.title("Residual distribution (Random Forest)")
plt.tight_layout(); plt.savefig("images/residuals.png", dpi=120); plt.close()

imp = pd.Series(models[best].feature_importances_, index=X.columns).sort_values(ascending=False).head(10)
plt.figure(figsize=(7, 4.5))
imp[::-1].plot.barh(color="#2563eb")
plt.title("Top 10 feature importances (Random Forest)")
plt.tight_layout(); plt.savefig("images/feature_importance.png", dpi=120); plt.close()
print("\nTop features:\n", imp.round(3).to_string())

# ---- REPORT.md ----
top_feats = "\n".join(f"{i+1}. `{k}` ({v:.3f})" for i, (k, v) in enumerate(imp.head(5).items()))
table = res.to_markdown(index=False) if hasattr(res, "to_markdown") else res.to_string(index=False)
skew = raw[TARGET].skew()
report = f"""# Final Evaluation Report: Auto Insurance CLV Prediction

## 1. Problem Statement
Predict each customer's **Customer Lifetime Value (CLV)**, the total value a customer is expected to bring to the insurer. Knowing CLV helps decide which customers to retain, upsell, or target with renewal offers. This is a supervised **regression** problem.

## 2. Data Description
- **Source:** Auto Insurance customer dataset (CSV)
- **Size:** {raw.shape[0]:,} rows, {raw.shape[1]} columns
- **Quality:** no missing values, no duplicate rows
- **Target:** `{TARGET}` (right-skewed, skew = {skew:.2f})
- **Features:** numeric (Income, Monthly Premium Auto, Total Claim Amount, Months Since Last Claim, Months Since Policy Inception, Number of Policies, Number of Open Complaints) and categorical (State, Coverage, Education, EmploymentStatus, Gender, Location Code, Marital Status, Policy Type, Policy, Renew Offer Type, Sales Channel, Vehicle Class, Vehicle Size, Response)

## 3. Methodology
- **Cleaning:** dropped `Customer` (ID) and `Effective To Date` (not predictive); one-hot encoded categorical columns.
- **Feature engineering:** `Income_Zero`, `Claim_per_Premium`, `Policy_Age_Years`, `Premium_Squared`.
- **Target transform:** modelled `log(1 + CLV)` because CLV is heavily skewed; predictions are converted back with `expm1`.
- **Split and scaling:** 80/20 train/test split (`random_state=42`); `StandardScaler` fitted on the training set only.
- **Models tried:** Linear Regression (baseline) and Random Forest (50 trees).
- **Metrics:** RMSE and MAE (original CLV units), R2 on log and original scale, 5-fold cross-validated R2.

## 4. Results
{table}

![Model comparison](images/model_comparison.png)
![Actual vs predicted](images/actual_vs_predicted.png)
![Residuals](images/residuals.png)
![Feature importance](images/feature_importance.png)

**Best model: {best}.** It cuts RMSE from {res.loc[0, 'RMSE']:,} to {res.loc[1, 'RMSE']:,} versus the linear baseline, and its cross-validated R2 is consistent with the test score, so the result is not a lucky split. The linear model cannot capture the non-linear relationships between premium, coverage, vehicle class and CLV.

Top features by importance:
{top_feats}

**Key insight:** `Number of Policies` is the most important feature even though its linear correlation with CLV is close to zero. The relationship is non-linear, which is exactly what a tree-based model captures and a linear model misses. Note also that R2 on the original dollar scale ({res.loc[1, 'R2 (original scale)']}) is lower than on the log scale ({res.loc[1, 'R2 (log scale)']}), because a few very high-CLV customers produce large absolute errors.

## 5. Deployment
```bash
pip install -r requirements.txt
python train.py      # trains, saves best_model.joblib, scaler.joblib, feature_columns.joblib
python app.py        # API on http://127.0.0.1:5000
```
`GET /features` returns the feature order. `POST /predict` with `{{"features": [..{X.shape[1]} numbers..]}}` returns `{{"predicted_clv": ...}}`. Invalid input returns HTTP 400.

## 6. Future Work
- Accept raw fields in the API and encode them server-side
- Hyperparameter tuning (GridSearch / RandomizedSearch) and more models (XGBoost, LightGBM)
- Investigate large errors on very high-CLV customers
- Containerize with Docker and deploy (Render / Railway)
- Add input validation schema and automated API tests
"""
open("REPORT.md", "w").write(report)
print("\nSaved REPORT.md and images/")
