import os, sys
import pandas as pd
import pytest
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from features import add_features
from app import app, validate

GOOD = {"age": 40, "sex": "male", "bmi": 32.0, "children": 2, "smoker": "yes", "region": "southeast"}


def test_add_features():
    df = add_features(pd.DataFrame([GOOD]))
    assert df.loc[0, "bmi_category"] == "obese"
    assert df.loc[0, "age_group"] == "31-45"
    assert df.loc[0, "obese_smoker"] == 1


@pytest.mark.parametrize("field,value", [("age", 5), ("bmi", 200), ("smoker", "maybe"), ("region", "mars")])
def test_validation_rejects_bad_input(field, value):
    with pytest.raises(ValueError):
        validate({**GOOD, field: value})


def test_health_and_bad_request():
    c = app.test_client()
    assert c.get("/health").json == {"status": "ok"}
    assert c.post("/predict", json={**GOOD, "age": 3}).status_code == 400


@pytest.mark.skipif(not os.path.exists("models/insurance_model.joblib"), reason="train the model first")
def test_prediction_smoker_costs_more():
    c = app.test_client()
    smoker = c.post("/predict", json=GOOD).json["premium"]
    non = c.post("/predict", json={**GOOD, "smoker": "no"}).json["premium"]
    assert smoker > non > 0
