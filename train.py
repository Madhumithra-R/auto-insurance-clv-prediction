"""Train and compare models for Customer Lifetime Value prediction."""
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

DATA_PATH = "AutoInsurance.csv"
TARGET = "Customer Lifetime Value"


def build_features(df):
    df = df.copy()
    df["Income_Zero"] = (df["Income"] == 0).astype(int)
    df["Claim_per_Premium"] = df["Total Claim Amount"] / df["Monthly Premium Auto"]
    df["Policy_Age_Years"] = df["Months Since Policy Inception"] / 12
    df["Premium_Squared"] = df["Monthly Premium Auto"] ** 2
    df = df.drop(columns=["Customer", "Effective To Date"])
    return pd.get_dummies(df, drop_first=True)


def main():
    df = build_features(pd.read_csv(DATA_PATH))
    X = df.drop(columns=[TARGET])
    y = np.log1p(df[TARGET])  # CLV is right-skewed, so model log(CLV)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train.values)
    X_test_s = scaler.transform(X_test.values)

    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(
            n_estimators=50, random_state=42, n_jobs=-1
        ),
    }

    results, best_name, best_r2 = [], None, -np.inf
    for name, model in models.items():
        model.fit(X_train_s, y_train)
        pred = model.predict(X_test_s)
        rmse = np.sqrt(mean_squared_error(np.expm1(y_test), np.expm1(pred)))
        r2 = r2_score(y_test, pred)
        results.append((name, round(rmse, 1), round(r2, 3)))
        if r2 > best_r2:
            best_name, best_r2 = name, r2

    print(pd.DataFrame(results, columns=["Model", "RMSE", "R2"]))
    print("Best model:", best_name)

    joblib.dump(models[best_name], "best_model.joblib", compress=3)
    joblib.dump(scaler, "scaler.joblib")
    joblib.dump(list(X.columns), "feature_columns.joblib")
    print("Saved best_model.joblib, scaler.joblib, feature_columns.joblib")


if __name__ == "__main__":
    main()
