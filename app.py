"""Flask API that serves the trained CLV model.

Accepts either raw customer fields (recommended) or a pre-encoded feature array.
"""
import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, request

app = Flask(__name__)


def load_artifacts():
    return (joblib.load("best_model.joblib"),
            joblib.load("scaler.joblib"),
            joblib.load("feature_columns.joblib"))


try:
    model, scaler, feature_columns = load_artifacts()
except Exception:
    # Model files missing or saved with a different scikit-learn version:
    # retrain with the installed version, then load.
    import train
    train.main()
    model, scaler, feature_columns = load_artifacts()

REQUIRED_FIELDS = [
    "State", "Response", "Coverage", "Education", "EmploymentStatus", "Gender",
    "Income", "Location Code", "Marital Status", "Monthly Premium Auto",
    "Months Since Last Claim", "Months Since Policy Inception",
    "Number of Open Complaints", "Number of Policies", "Policy Type", "Policy",
    "Renew Offer Type", "Sales Channel", "Total Claim Amount",
    "Vehicle Class", "Vehicle Size",
]


def encode_raw(record):
    """Apply the same feature engineering and one-hot encoding as train.py."""
    df = pd.DataFrame([record])
    df["Income_Zero"] = (df["Income"].astype(float) == 0).astype(int)
    df["Claim_per_Premium"] = df["Total Claim Amount"].astype(float) / df["Monthly Premium Auto"].astype(float)
    df["Policy_Age_Years"] = df["Months Since Policy Inception"].astype(float) / 12
    df["Premium_Squared"] = df["Monthly Premium Auto"].astype(float) ** 2
    df = pd.get_dummies(df)
    # columns not present get 0; columns dropped by drop_first in training are ignored
    return df.reindex(columns=feature_columns, fill_value=0).astype(float)


def predict_clv(x_df):
    scaled = scaler.transform(x_df.values)
    return round(float(np.expm1(model.predict(scaled)[0])), 2)


@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "message": "CLV prediction API. POST raw customer fields to /predict",
        "required_fields": REQUIRED_FIELDS,
    })


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True)
    if not data:
        return jsonify({"error": "Send a JSON body"}), 400

    # Option 1: pre-encoded feature array
    if "features" in data:
        try:
            x = np.array(data["features"], dtype=float).reshape(1, -1)
        except (ValueError, TypeError):
            return jsonify({"error": "features must be a list of numbers"}), 400
        if x.shape[1] != len(feature_columns):
            return jsonify({"error": f"Expected {len(feature_columns)} features, got {x.shape[1]}"}), 400
        return jsonify({"predicted_clv": predict_clv(pd.DataFrame(x, columns=feature_columns))})

    # Option 2: raw fields
    missing = [f for f in REQUIRED_FIELDS if f not in data]
    if missing:
        return jsonify({"error": "Missing fields", "missing": missing}), 400
    try:
        x_df = encode_raw({f: data[f] for f in REQUIRED_FIELDS})
    except (ValueError, TypeError, ZeroDivisionError):
        return jsonify({"error": "Invalid value in numeric fields"}), 400
    if not np.isfinite(x_df.values).all():
        return jsonify({"error": "Invalid numeric values (e.g. Monthly Premium Auto must be > 0)"}), 400
    return jsonify({"predicted_clv": predict_clv(x_df)})


if __name__ == "__main__":
    app.run(port=5000)
