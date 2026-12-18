"""Compare Random Forest and XGBoost with hyperparameter tuning."""
import time
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from xgboost import XGBRegressor
from train import build_features, DATA_PATH, TARGET

df = build_features(pd.read_csv(DATA_PATH))
X = df.drop(columns=[TARGET])
y = np.log1p(df[TARGET])
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
# tree models do not need scaling

searches = {
    "Random Forest (tuned)": RandomizedSearchCV(
        RandomForestRegressor(random_state=42, n_jobs=-1),
        {"n_estimators": [100, 200, 300], "max_depth": [None, 10, 20],
         "min_samples_leaf": [1, 2, 4], "max_features": ["sqrt", 0.5, 1.0]},
        n_iter=10, cv=3, scoring="r2", random_state=42),
    "XGBoost (tuned)": RandomizedSearchCV(
        XGBRegressor(random_state=42, n_jobs=-1),
        {"n_estimators": [100, 200, 300], "max_depth": [3, 5, 7],
         "learning_rate": [0.03, 0.05, 0.1, 0.2], "subsample": [0.7, 0.85, 1.0],
         "colsample_bytree": [0.7, 0.85, 1.0]},
        n_iter=10, cv=3, scoring="r2", random_state=42),
}

rows = []
for name, search in searches.items():
    t = time.time()
    search.fit(X_train, y_train)
    pred = search.predict(X_test)
    rows.append({
        "Model": name,
        "RMSE": round(np.sqrt(mean_squared_error(np.expm1(y_test), np.expm1(pred))), 1),
        "R2 (log)": round(r2_score(y_test, pred), 3),
        "Best params": search.best_params_,
        "Time (s)": round(time.time() - t, 1),
    })
print(pd.DataFrame(rows).to_string(index=False))
