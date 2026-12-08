
import pandas as pd


def create_demand_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create time-series features for each store-product combination.

    Input must contain daily demand observations.
    """

    required = [
        "date",
        "store_id",
        "product_id",
        "units_sold",
    ]

    missing = [col for col in required if col not in df.columns]

    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    if df.empty:
        raise ValueError("Input dataset cannot be empty.")

    data = df.copy()
    data["date"] = pd.to_datetime(data["date"])

    data = data.sort_values(
        ["store_id", "product_id", "date"]
    ).reset_index(drop=True)

    group_columns = ["store_id", "product_id"]

    if data.duplicated(
        subset=group_columns + ["date"]
    ).any():
        raise ValueError(
            "Duplicate dates found for a store-product combination."
        )

    grouped = data.groupby(group_columns)["units_sold"]

    data["day_of_week"] = data["date"].dt.day_of_week
    data["day_of_month"] = data["date"].dt.day
    data["month"] = data["date"].dt.month
    data["quarter"] = data["date"].dt.quarter
    data["is_weekend"] = (
        data["day_of_week"] >= 5
    ).astype(int)

    # Lag features: shift first to prevent current-day leakage.
    for lag in [1, 7, 14]:
        data[f"lag_{lag}"] = grouped.shift(lag)

    # Rolling features use only observations before the current day.
    for window in [7, 14]:
        data[f"rolling_mean_{window}"] = (
            data.groupby(group_columns)["units_sold"]
            .transform(
                lambda series: series.shift(1).rolling(
                    window=window,
                    min_periods=window,
                ).mean()
            )
        )

    data = data.dropna().reset_index(drop=True)

    return data
