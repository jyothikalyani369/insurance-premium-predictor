"""Creates a synthetic insurance dataset (same columns as the popular Kaggle 'insurance.csv').

For a stronger project, download the REAL dataset from Kaggle ("Medical Cost Personal Datasets")
and save it as data/insurance.csv, then skip this script.
"""
import numpy as np
import pandas as pd


def make(n: int = 2000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    age = rng.integers(18, 65, n)
    sex = rng.choice(["male", "female"], n)
    bmi = np.clip(rng.normal(30.5, 6.0, n), 15, 53).round(1)
    children = rng.choice([0, 1, 2, 3, 4, 5], n, p=[0.43, 0.24, 0.18, 0.11, 0.03, 0.01])
    smoker = rng.choice(["yes", "no"], n, p=[0.2, 0.8])
    region = rng.choice(["northeast", "northwest", "southeast", "southwest"], n)

    charges = (2000 + 250 * (age - 18) + 420 * children
               + np.where(smoker == "yes", 12000 + 450 * np.clip(bmi - 25, 0, None) * (bmi >= 30), 0)
               + np.where(smoker == "yes", 9000, 0)
               + np.where(bmi >= 30, 700, 0)
               + np.where(region == "southeast", 600, 0))
    charges = charges * rng.lognormal(0, 0.18, n)
    return pd.DataFrame({"age": age, "sex": sex, "bmi": bmi, "children": children,
                         "smoker": smoker, "region": region, "charges": charges.round(2)})


if __name__ == "__main__":
    make().to_csv("data/insurance.csv", index=False)
    print("Saved data/insurance.csv")
