
import pandas as pd


def preprocess_demand_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Prepare retail demand data for analysis and forecasting.

    The source data is monthly, so this function preserves
    the original monthly frequency.
    """

    if df.empty:
        raise ValueError("Input dataset cannot be empty.")

    data = df.copy()

    required_columns = [
        "date",
        "store_id",
        "product_id",
        "category",
        "region",
        "units_sold",
        "unit_price",
        "unit_cost",
        "inventory_level",
        "lead_time_days",
    ]

    missing = [
        col for col in required_columns
        if col not in data.columns
    ]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    data["date"] = pd.to_datetime(data["date"])

    numeric_columns = [
        "units_sold",
        "unit_price",
        "unit_cost",
        "inventory_level",
        "lead_time_days",
    ]

    for column in numeric_columns:
        data[column] = pd.to_numeric(
            data[column], errors="raise"
        )

    if data[numeric_columns].isnull().any().any():
        raise ValueError("Numeric columns contain missing values.")

    if (data["units_sold"] < 0).any():
        raise ValueError("Units sold cannot be negative.")

    if (data["unit_price"] < 0).any():
        raise ValueError("Unit price cannot be negative.")

    if (data["unit_cost"] < 0).any():
        raise ValueError("Unit cost cannot be negative.")

    if (data["inventory_level"] < 0).any():
        raise ValueError("Inventory cannot be negative.")

    if (data["lead_time_days"] <= 0).any():
        raise ValueError("Lead time must be positive.")

    data["revenue"] = (
        data["units_sold"] * data["unit_price"]
    )

    data["cost"] = (
        data["units_sold"] * data["unit_cost"]
    )

    data["profit"] = data["revenue"] - data["cost"]

    data["profit_margin"] = (
        data["profit"] / data["revenue"].replace(0, pd.NA)
    ).fillna(0)

    data["year"] = data["date"].dt.year
    data["month"] = data["date"].dt.month
    data["quarter"] = data["date"].dt.quarter

    data = data.sort_values(
        ["store_id", "product_id", "date"]
    ).reset_index(drop=True)

    return data


def aggregate_monthly_demand(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """Aggregate demand by month, store and product."""

    if df.empty:
        raise ValueError("Input dataset cannot be empty.")

    data = df.copy()
    data["date"] = pd.to_datetime(data["date"])

    data["month"] = (
        data["date"].dt.to_period("M").dt.to_timestamp()
    )

    grouped = (
        data.groupby(
            ["month", "store_id", "product_id"],
            as_index=False,
        )
        .agg(
            units_sold=("units_sold", "sum"),
            revenue=("revenue", "sum"),
            cost=("cost", "sum"),
            profit=("profit", "sum"),
            inventory_level=("inventory_level", "last"),
            lead_time_days=("lead_time_days", "mean"),
            category=("category", "first"),
            region=("region", "first"),
        )
        .rename(columns={"month": "date"})
    )

    return grouped.sort_values(
        ["store_id", "product_id", "date"]
    ).reset_index(drop=True)
