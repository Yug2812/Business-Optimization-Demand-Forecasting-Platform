
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from xgboost import XGBRegressor

from src.feature_engineering.features import create_demand_features


FEATURE_COLUMNS = [
    "day_of_week",
    "day_of_month",
    "month",
    "quarter",
    "is_weekend",
    "lag_1",
    "lag_7",
    "lag_14",
    "rolling_mean_7",
    "rolling_mean_14",
]


def evaluate_predictions(actual, predicted):
    """Calculate forecasting evaluation metrics."""

    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    mae = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))

    nonzero = actual != 0

    mape = (
        np.mean(
            np.abs(
                (actual[nonzero] - predicted[nonzero])
                / actual[nonzero]
            )
        ) * 100
        if nonzero.any()
        else np.nan
    )

    return {
        "MAE": round(float(mae), 3),
        "RMSE": round(float(rmse), 3),
        "MAPE": round(float(mape), 2),
    }


def train_forecasting_models(df: pd.DataFrame):
    """
    Train and compare forecasting models.

    Uses a chronological split independently for each
    store-product series.
    """

    features = create_demand_features(df)

    # Keep all observations from a date together.
    unique_dates = np.sort(features["date"].unique())
    split_index = int(len(unique_dates) * 0.8)

    if split_index <= 0 or split_index >= len(unique_dates):
        raise ValueError("Insufficient dates for chronological split.")

    split_date = unique_dates[split_index]

    train = features[features["date"] < split_date].copy()
    test = features[features["date"] >= split_date].copy()

    if train.empty or test.empty:
        raise ValueError("Training or testing dataset is empty.")

    X_train = train[FEATURE_COLUMNS]
    y_train = train["units_sold"]

    X_test = test[FEATURE_COLUMNS]
    y_test = test["units_sold"]

    results = {}

    # Naive baseline: previous day's demand.
    results["Naive Baseline"] = evaluate_predictions(
        y_test,
        test["lag_1"],
    )

    models = {
        "Random Forest": RandomForestRegressor(
            n_estimators=200,
            max_depth=12,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
        ),
        "XGBoost": XGBRegressor(
            n_estimators=250,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            objective="reg:squarederror",
            random_state=42,
            n_jobs=4,
        ),
    }

    predictions = {}

    for name, model in models.items():
        model.fit(X_train, y_train)

        predicted = np.maximum(
            model.predict(X_test),
            0,
        )

        predictions[name] = predicted
        results[name] = evaluate_predictions(
            y_test,
            predicted,
        )

    # Save trained models.
    model_dir = Path("models")
    model_dir.mkdir(parents=True, exist_ok=True)

    for name, model in models.items():
        filename = name.lower().replace(" ", "_") + ".joblib"
        joblib.dump(model, model_dir / filename)

    comparison = pd.DataFrame(results).T
    comparison.index.name = "Model"

    test_results = test[
        ["date", "store_id", "product_id", "units_sold", "lag_1"]
    ].copy()

    test_results["baseline_prediction"] = test["lag_1"].to_numpy()

    for name, predicted in predictions.items():
        column = name.lower().replace(" ", "_") + "_prediction"
        test_results[column] = predicted

    return {
        "comparison": comparison,
        "predictions": test_results,
        "split_date": pd.Timestamp(split_date),
        "train_records": len(train),
        "test_records": len(test),
    }
