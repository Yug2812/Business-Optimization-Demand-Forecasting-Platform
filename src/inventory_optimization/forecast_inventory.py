
import math

import numpy as np
import pandas as pd


def calculate_forecast_inventory_metrics(
    historical_df: pd.DataFrame,
    forecast_df: pd.DataFrame,
    service_level_z: float = 1.65,
) -> pd.DataFrame:
    """
    Calculate inventory requirements using forecasted demand.

    Safety stock uses historical demand variability.
    Reorder point uses forecasted demand during lead time.
    Target stock uses forecasted demand over the available
    forecast horizon plus safety stock.
    """

    if historical_df.empty or forecast_df.empty:
        raise ValueError(
            "Historical data and forecasts cannot be empty."
        )

    if service_level_z <= 0:
        raise ValueError(
            "Service level Z-score must be positive."
        )

    historical = historical_df.copy()
    forecasts = forecast_df.copy()

    historical["date"] = pd.to_datetime(historical["date"])
    forecasts["date"] = pd.to_datetime(forecasts["date"])

    historical_required = [
        "date",
        "store_id",
        "product_id",
        "units_sold",
        "inventory_level",
        "lead_time_days",
    ]

    forecast_required = [
        "date",
        "store_id",
        "product_id",
        "forecasted_demand",
    ]

    missing_historical = [
        col
        for col in historical_required
        if col not in historical.columns
    ]

    missing_forecast = [
        col
        for col in forecast_required
        if col not in forecasts.columns
    ]

    if missing_historical or missing_forecast:
        raise ValueError(
            f"Missing historical columns: {missing_historical}; "
            f"missing forecast columns: {missing_forecast}"
        )

    if historical[historical_required].isnull().any().any():
        raise ValueError(
            "Historical inventory data contains missing values."
        )

    if forecasts[forecast_required].isnull().any().any():
        raise ValueError(
            "Forecast data contains missing values."
        )

    if (historical["units_sold"] < 0).any():
        raise ValueError(
            "Historical demand cannot be negative."
        )

    if (historical["inventory_level"] < 0).any():
        raise ValueError(
            "Inventory cannot be negative."
        )

    if (historical["lead_time_days"] <= 0).any():
        raise ValueError(
            "Lead time must be positive."
        )

    if (forecasts["forecasted_demand"] < 0).any():
        raise ValueError(
            "Forecasted demand cannot be negative."
        )

    if forecasts.duplicated(
        ["date", "store_id", "product_id"]
    ).any():
        raise ValueError(
            "Duplicate forecast records found."
        )

    forecast_horizon = forecasts["date"].nunique()

    if forecast_horizon == 0:
        raise ValueError(
            "No forecast dates available."
        )

    results = []

    historical_groups = historical.groupby(
        ["store_id", "product_id"]
    )

    forecast_groups = {
        key: group.sort_values("date")
        for key, group in forecasts.groupby(
            ["store_id", "product_id"]
        )
    }

    for key, group in historical_groups:

        store, product = key

        group = group.sort_values("date")

        future = forecast_groups.get(key)

        if future is None or len(future) != forecast_horizon:
            raise ValueError(
                f"Missing or incomplete forecasts for "
                f"{store}, {product}."
            )

        daily_history = (
            group.set_index("date")["units_sold"]
            .resample("D")
            .sum()
            .fillna(0)
        )

        demand_std = float(
            daily_history.std(ddof=1)
        )

        if not np.isfinite(demand_std):
            demand_std = 0.0

        current_inventory = float(
            group.iloc[-1]["inventory_level"]
        )

        lead_time = int(
            group.iloc[-1]["lead_time_days"]
        )

        if lead_time > len(future):
            raise ValueError(
                f"Forecast horizon is shorter than lead time "
                f"for {store}, {product}."
            )

        expected_lead_time_demand = float(
            future.head(lead_time)["forecasted_demand"].sum()
        )

        expected_horizon_demand = float(
            future["forecasted_demand"].sum()
        )

        safety_stock = (
            service_level_z
            * demand_std
            * math.sqrt(lead_time)
        )

        reorder_point = (
            expected_lead_time_demand + safety_stock
        )

        target_stock = (
            expected_horizon_demand + safety_stock
        )

        average_forecast_demand = (
            expected_horizon_demand / forecast_horizon
        )

        days_of_cover = (
            current_inventory / average_forecast_demand
            if average_forecast_demand > 0
            else float("inf")
        )

        reorder_quantity = max(
            0,
            math.ceil(target_stock - current_inventory),
        )

        if current_inventory <= reorder_point:
            inventory_status = "Stockout Risk"

        elif current_inventory > target_stock * 1.5:
            inventory_status = "Overstock Risk"

        else:
            inventory_status = "Healthy"

        results.append({
            "store_id": store,
            "product_id": product,
            "avg_daily_demand": round(
                average_forecast_demand, 2
            ),
            "demand_std": round(
                demand_std, 2
            ),
            "current_inventory": round(
                current_inventory, 2
            ),
            "lead_time_days": lead_time,
            "expected_lead_time_demand": round(
                expected_lead_time_demand, 2
            ),
            "forecast_horizon_demand": round(
                expected_horizon_demand, 2
            ),
            "safety_stock": round(
                safety_stock, 2
            ),
            "reorder_point": round(
                reorder_point, 2
            ),
            "target_stock": round(
                target_stock, 2
            ),
            "days_of_cover": round(
                days_of_cover, 2
            ),
            "reorder_quantity": reorder_quantity,
            "inventory_status": inventory_status,
        })

    return pd.DataFrame(results)
