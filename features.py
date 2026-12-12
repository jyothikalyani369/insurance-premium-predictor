"""Shared feature engineering, used in training AND inside the saved pipeline."""
import pandas as pd

NUMERIC = ["age", "bmi", "children", "obese_smoker"]
CATEGORICAL = ["sex", "smoker", "region", "bmi_category", "age_group"]
RAW_COLUMNS = ["age", "sex", "bmi", "children", "smoker", "region"]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["bmi_category"] = pd.cut(
        df["bmi"], [0, 18.5, 25, 30, 200],
        labels=["underweight", "normal", "overweight", "obese"]).astype(str)
    df["age_group"] = pd.cut(
        df["age"], [0, 30, 45, 60, 200], labels=["18-30", "31-45", "46-60", "60+"]).astype(str)
    df["obese_smoker"] = ((df["bmi"] >= 30) & (df["smoker"] == "yes")).astype(int)
    return df
