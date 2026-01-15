import argparse
import os
from dataclasses import dataclass
from typing import Dict, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBRegressor


PERISHABLES = {
    "Dairy",
    "Meat",
    "Fruits and Vegetables",
    "Breakfast",
    "Breads",
    "Seafood",
}


@dataclass(frozen=True)
class Config:
    target: str = "Product_Store_Sales_Total"
    drop_cols: Tuple[str, ...] = (
        "Product_Id",
        "Product_Type",
        "Store_Id",
        "Store_Establishment_Year",
    )
    store_age_reference_year: int = 2025


def add_features(df: pd.DataFrame, reference_year: int) -> pd.DataFrame:
    df = df.copy()
    df["Product_Sugar_Content"] = df["Product_Sugar_Content"].replace({"reg": "Regular"})
    df["Product_Id_char"] = df["Product_Id"].astype(str).str[:2]
    df["Store_Age_Years"] = reference_year - df["Store_Establishment_Year"]
    df["Product_Type_Category"] = np.where(
        df["Product_Type"].isin(PERISHABLES), "Perishables", "Non Perishables"
    )
    return df


def build_preprocessor(X: pd.DataFrame) -> Pipeline:
    categorical = X.select_dtypes(include=["object", "category"]).columns.tolist()
    return make_column_transformer(
        (Pipeline([("onehot", OneHotEncoder(handle_unknown="ignore"))]), categorical),
        remainder="passthrough",
    )


def metrics(model: Pipeline, X: pd.DataFrame, y: pd.Series) -> Dict[str, float]:
    pred = model.predict(X)
    return {
        "RMSE": float(np.sqrt(mean_squared_error(y, pred))),
        "MAE": float(mean_absolute_error(y, pred)),
        "MAPE": float(mean_absolute_percentage_error(y, pred)),
        "R2": float(r2_score(y, pred)),
    }


def tune_random_forest(
    preprocessor: Pipeline, X_train: pd.DataFrame, y_train: pd.Series
) -> Tuple[Pipeline, Dict]:
    model = make_pipeline(preprocessor, RandomForestRegressor(random_state=1))
    param_grid = {
        "randomforestregressor__max_depth": [None, 5, 10, 15, 20],
        "randomforestregressor__max_features": ["sqrt", "log2", 0.8],
        "randomforestregressor__n_estimators": [200, 500, 800],
    }
    grid = GridSearchCV(model, param_grid, scoring="r2", cv=3, n_jobs=-1)
    grid.fit(X_train, y_train)
    best_model = grid.best_estimator_
    best_params = grid.best_params_
    return best_model, best_params


def tune_xgboost(
    preprocessor: Pipeline, X_train: pd.DataFrame, y_train: pd.Series
) -> Tuple[Pipeline, Dict]:
    model = make_pipeline(preprocessor, XGBRegressor(random_state=1))
    param_grid = {
        "xgbregressor__n_estimators": [300, 600, 900],
        "xgbregressor__subsample": [0.7, 0.9],
        "xgbregressor__gamma": [0, 0.1, 0.3],
        "xgbregressor__colsample_bytree": [0.7, 0.9],
        "xgbregressor__colsample_bylevel": [0.7, 0.9, 1.0],
    }
    grid = GridSearchCV(model, param_grid, scoring="r2", cv=3, n_jobs=-1)
    grid.fit(X_train, y_train)
    best_model = grid.best_estimator_
    best_params = grid.best_params_
    return best_model, best_params


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", required=True, help="Path to SuperKart.csv")
    parser.add_argument("--output_dir", default="artifacts", help="Where to save artifacts")
    parser.add_argument(
        "--final_model",
        choices=["rf", "xgb"],
        default="rf",
        help="Which tuned model to serialize",
    )
    args = parser.parse_args()

    cfg = Config()

    df = pd.read_csv(args.data_path)
    df = add_features(df, cfg.store_age_reference_year)

    y = df[cfg.target]
    X = df.drop(columns=[cfg.target, *cfg.drop_cols])

    preprocessor = build_preprocessor(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=1, shuffle=True
    )

    rf_tuned, rf_params = tune_random_forest(preprocessor, X_train, y_train)
    xgb_tuned, xgb_params = tune_xgboost(preprocessor, X_train, y_train)

    rf_train = metrics(rf_tuned, X_train, y_train)
    rf_test = metrics(rf_tuned, X_test, y_test)

    xgb_train = metrics(xgb_tuned, X_train, y_train)
    xgb_test = metrics(xgb_tuned, X_test, y_test)

    results = pd.DataFrame(
        [
            {"Model": "RF Tuned", "Split": "train", **rf_train},
            {"Model": "RF Tuned", "Split": "test", **rf_test},
            {"Model": "XGB Tuned", "Split": "train", **xgb_train},
            {"Model": "XGB Tuned", "Split": "test", **xgb_test},
        ]
    ).sort_values(["Split", "R2"], ascending=[True, False])

    print("\nBest params:")
    print(f"RF Tuned:  {rf_params}")
    print(f"XGB Tuned: {xgb_params}")

    print("\nMetrics:")
    print(results.to_string(index=False))

    os.makedirs(args.output_dir, exist_ok=True)

    final = rf_tuned if args.final_model == "rf" else xgb_tuned
    model_name = "random_forest_tuned.joblib" if args.final_model == "rf" else "xgb_tuned.joblib"
    model_path = os.path.join(args.output_dir, model_name)

    joblib.dump(final, model_path)
    print(f"\nSaved model: {model_path}")


if __name__ == "__main__":
    main()

