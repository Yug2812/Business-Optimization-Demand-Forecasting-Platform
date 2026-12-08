
import numpy as np
import pandas as pd


Z_SCORE = 1.65


def calculate_inventory_metrics(
    df: pd.DataFrame,
    forecast_days: int = 30,
) -> pd.DataFrame:
    """
    Calculate inventory planning metrics per store and product.

    Uses historical daily demand and the latest inventory level.
    """

    required = [
        "date",
        "store_id",
        "product_id",
        "units_sold",
        "inventory_level",
        "lead_time_days",
    ]

    missing = [col for col in required if col not in df.columns]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    if df.empty:
        raise ValueError("Input dataset cannot be empty.")

    if forecast_days <= 0:
        raise ValueError("Forecast horizon must be positive.")

    data = df.copy()
    data["date"] = pd.to_datetime(data["date"])

    if data[required].isnull().any().any():
        raise ValueError("Required inventory fields contain missing values.")

    if (data["units_sold"] < 0).any():
        raise ValueError("Demand cannot be negative.")

    if (data["inventory_level"] < 0).any():
        raise ValueError("Inventory cannot be negative.")

    if (data["lead_time_days"] <= 0).any():
        raise ValueError("Lead time must be positive.")

    results = []

    for (store, product), group in data.groupby(
        ["store_id", "product_id"]
    ):
        group = group.sort_values("date")

        if group["date"].duplicated().any():
            raise ValueError(
                f"Duplicate dates for {store} and {product}."
            )

        # Fill missing calendar dates with zero demand.
        daily = (
            group.set_index("date")["units_sold"]
            .asfreq("D", fill_value=0)
        )

        average_demand = float(daily.mean())
        demand_std = float(daily.std(ddof=1)) if len(daily) > 1 else 0.0

        latest_inventory = float(
            group.iloc[-1]["inventory_level"]
        )

        lead_time = float(
            group["lead_time_days"].iloc[-1]
        )

        safety_stock = Z_SCORE * demand_std * np.sqrt(lead_time)

        reorder_point = (
            average_demand * lead_time + safety_stock
        )

        target_stock = (
            average_demand * forecast_days + safety_stock
        )

        days_of_cover = (
            latest_inventory / average_demand
            if average_demand > 0
            else np.inf
        )

        reorder_quantity = max(
            0,
            int(np.ceil(target_stock - latest_inventory)),
        )

        if latest_inventory <= reorder_point:
            risk = "Stockout Risk"
        elif latest_inventory > target_stock * 1.5:
            risk = "Overstock Risk"
        else:
            risk = "Healthy"

        results.append({
            "store_id": store,
            "product_id": product,
            "average_daily_demand": round(average_demand, 2),
            "demand_std": round(demand_std, 2),
            "current_inventory": round(latest_inventory, 2),
            "lead_time_days": round(lead_time, 2),
            "safety_stock": round(safety_stock, 2),
            "reorder_point": round(reorder_point, 2),
            "target_stock": round(target_stock, 2),
            "days_of_cover": round(days_of_cover, 2),
            "reorder_quantity": reorder_quantity,
            "inventory_status": risk,
        })

    return pd.DataFrame(results)
