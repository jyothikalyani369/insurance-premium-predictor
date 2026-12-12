"""Flask web app + JSON API that predicts insurance premiums from user input."""
import json
import os

import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request

from features import RAW_COLUMNS

app = Flask(__name__)
MODEL_PATH = os.getenv("MODEL_PATH", "models/insurance_model.joblib")
_model = None


def get_model():
    global _model
    if _model is None:
        _model = joblib.load(MODEL_PATH)
    return _model


def validate(data: dict) -> dict:
    """Validate and convert raw input. Raises ValueError with a readable message."""
    try:
        clean = {
            "age": int(data["age"]),
            "sex": str(data["sex"]).lower(),
            "bmi": float(data["bmi"]),
            "children": int(data["children"]),
            "smoker": str(data["smoker"]).lower(),
            "region": str(data["region"]).lower(),
        }
    except KeyError as e:
        raise ValueError(f"Missing field: {e.args[0]}")
    except (TypeError, ValueError):
        raise ValueError("Age, BMI and children must be numbers.")
    if not 18 <= clean["age"] <= 100:
        raise ValueError("Age must be between 18 and 100.")
    if not 10 <= clean["bmi"] <= 60:
        raise ValueError("BMI must be between 10 and 60.")
    if not 0 <= clean["children"] <= 10:
        raise ValueError("Children must be between 0 and 10.")
    if clean["sex"] not in {"male", "female"}:
        raise ValueError("Sex must be male or female.")
    if clean["smoker"] not in {"yes", "no"}:
        raise ValueError("Smoker must be yes or no.")
    if clean["region"] not in {"northeast", "northwest", "southeast", "southwest"}:
        raise ValueError("Invalid region.")
    return clean


@app.get("/")
def index():
    metrics = {}
    if os.path.exists("reports/metrics.json"):
        with open("reports/metrics.json") as f:
            metrics = json.load(f)
    return render_template("index.html", metrics=metrics)


@app.post("/predict")
def predict():
    data = request.get_json(silent=True) or request.form.to_dict()
    try:
        clean = validate(data)
    except ValueError as e:
        return jsonify(error=str(e)), 400
    premium = float(get_model().predict(pd.DataFrame([clean], columns=RAW_COLUMNS))[0])
    return jsonify(premium=round(max(premium, 0), 2), input=clean)


@app.get("/health")
def health():
    return jsonify(status="ok")


if __name__ == "__main__":
    app.run(debug=True)
