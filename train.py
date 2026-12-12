"""EDA, model comparison, hyperparameter tuning, evaluation and saving of the best model."""
import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

from features import CATEGORICAL, NUMERIC, RAW_COLUMNS, add_features

SEED = 42


def make_pipeline(model) -> Pipeline:
    prep = ColumnTransformer([
        ("num", StandardScaler(), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])
    return Pipeline([("features", FunctionTransformer(add_features)), ("prep", prep),
                     ("model", model)])


def eda_plots(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    df["charges"].plot.hist(bins=40, ax=ax[0], title="Distribution of charges")
    df.boxplot("charges", by="smoker", ax=ax[1]); ax[1].set_title("Charges by smoker")
    ax[2].scatter(df["age"], df["charges"], c=(df["smoker"] == "yes"), cmap="coolwarm", s=8)
    ax[2].set(title="Age vs charges (red = smoker)", xlabel="age")
    plt.suptitle(""); plt.tight_layout()
    plt.savefig("reports/eda.png", dpi=130); plt.close()


def evaluate(name, pipe, X_test, y_test) -> dict:
    pred = pipe.predict(X_test)
    return {"model": name,
            "R2": round(r2_score(y_test, pred), 4),
            "MAE": round(mean_absolute_error(y_test, pred), 2),
            "RMSE": round(float(np.sqrt(mean_squared_error(y_test, pred))), 2)}


def main():
    df = pd.read_csv("data/insurance.csv")
    print(f"Rows: {len(df)}, missing values: {int(df.isna().sum().sum())}")
    df = df.dropna().drop_duplicates()
    eda_plots(df)

    X, y = df[RAW_COLUMNS], df["charges"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=SEED)

    results, fitted = [], {}
    for name, model in [("Linear Regression", LinearRegression()),
                        ("Random Forest", RandomForestRegressor(n_estimators=200, random_state=SEED))]:
        pipe = make_pipeline(model).fit(X_train, y_train)
        fitted[name] = pipe
        results.append(evaluate(name, pipe, X_test, y_test))

    search = RandomizedSearchCV(
        make_pipeline(XGBRegressor(random_state=SEED, n_jobs=-1)),
        {"model__n_estimators": [100, 200, 300, 400],
         "model__max_depth": [2, 3, 4, 5],
         "model__learning_rate": [0.03, 0.05, 0.1, 0.2],
         "model__subsample": [0.7, 0.85, 1.0],
         "model__colsample_bytree": [0.7, 0.85, 1.0]},
        n_iter=20, cv=3, scoring="r2", random_state=SEED, n_jobs=-1)
    search.fit(X_train, y_train)
    best = search.best_estimator_
    fitted["XGBoost (tuned)"] = best
    results.append(evaluate("XGBoost (tuned)", best, X_test, y_test))
    print("Best params:", search.best_params_)

    table = pd.DataFrame(results).sort_values("R2", ascending=False)
    print("\n", table.to_string(index=False))
    winner = table.iloc[0]["model"]

    # plots for the XGBoost model
    pred = best.predict(X_test)
    plt.figure(figsize=(5, 5))
    plt.scatter(y_test, pred, s=8)
    lim = [0, max(y_test.max(), pred.max())]
    plt.plot(lim, lim, "r--"); plt.xlabel("Actual"); plt.ylabel("Predicted")
    plt.title("Actual vs predicted (XGBoost)"); plt.tight_layout()
    plt.savefig("reports/actual_vs_predicted.png", dpi=130); plt.close()

    names = best.named_steps["prep"].get_feature_names_out()
    imp = pd.Series(best.named_steps["model"].feature_importances_, index=names).nlargest(10)
    imp[::-1].plot.barh(figsize=(7, 4), title="Top 10 feature importances")
    plt.tight_layout(); plt.savefig("reports/feature_importance.png", dpi=130); plt.close()

    joblib.dump(fitted[winner], "models/insurance_model.joblib")
    with open("reports/metrics.json", "w") as f:
        json.dump({"best_model": winner, "results": results,
                   "best_xgb_params": search.best_params_}, f, indent=2, default=str)
    print(f"\nSaved best model: {winner}")


if __name__ == "__main__":
    main()
