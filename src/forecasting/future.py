
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor

from src.feature_engineering.features import create_demand_features
from src.forecasting.train import FEATURE_COLUMNS


def generate_future_forecast(
    df: pd.DataFrame,
    horizon: int = 30,
) -> pd.DataFrame:
    """
    Generate recursive future demand forecasts for every
    store-product combination using Random Forest.

    The model is trained on all available historical observations.
    Each prediction is fed into the next forecast step.
    """

    if df.empty:
        raise ValueError("Input dataset cannot be empty.")

    if horizon <= 0:
        raise ValueError("Forecast horizon must be positive.")

    required = [
        "date",
        "store_id",
        "product_id",
        "units_sold",
    ]

    missing = [col for col in required if col not in df.columns]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    data = df.copy()
    data["date"] = pd.to_datetime(data["date"])

    features = create_demand_features(data)

    if features.empty:
        raise ValueError("Not enough historical observations.")

    model = RandomForestRegressor(
        n_estimators=200,
        max_depth=12,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
    )

    model.fit(
        features[FEATURE_COLUMNS],
        features["units_sold"],
    )

    forecasts = []

    for (store, product), group in data.groupby(
        ["store_id", "product_id"]
    ):

        group = group.sort_values("date")

        history = group["units_sold"].astype(float).tolist()
        last_date = group["date"].max()

        if len(history) < 14:
            raise ValueError(
                f"At least 14 observations required for {store}, {product}."
            )

        for step in range(1, horizon + 1):

            forecast_date = last_date + pd.Timedelta(days=step)

            previous_7 = history[-7:]
            previous_14 = history[-14:]

            row = pd.DataFrame([{
                "day_of_week": forecast_date.day_of_week,
                "day_of_month": forecast_date.day,
                "month": forecast_date.month,
                "quarter": forecast_date.quarter,
                "is_weekend": int(forecast_date.day_of_week >= 5),
                "lag_1": history[-1],
                "lag_7": history[-7],
                "lag_14": history[-14],
                "rolling_mean_7": np.mean(previous_7),
                "rolling_mean_14": np.mean(previous_14),
            }])

            prediction = max(
                0.0,
                float(model.predict(row[FEATURE_COLUMNS])[0]),
            )

            forecasts.append({
                "date": forecast_date,
                "store_id": store,
                "product_id": product,
                "forecasted_demand": round(prediction, 2),
            })

            # Recursive prediction: use predicted demand
            # as history for the next forecast day.
            history.append(prediction)

    return pd.DataFrame(forecasts)
