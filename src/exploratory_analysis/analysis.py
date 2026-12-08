
import pandas as pd


def get_demand_insights(df: pd.DataFrame) -> dict:
    """Generate business insights from preprocessed demand data."""

    if df.empty:
        raise ValueError("Input dataset cannot be empty.")

    product_demand = (
        df.groupby("product_id")["units_sold"]
        .sum()
        .sort_values(ascending=False)
    )

    store_demand = (
        df.groupby("store_id")["units_sold"]
        .sum()
        .sort_values(ascending=False)
    )

    category_demand = (
        df.groupby("category")["units_sold"]
        .sum()
        .sort_values(ascending=False)
    )

    monthly_demand = (
        df.groupby("month")["units_sold"]
        .sum()
        .sort_index()
    )

    return {
        "total_units_sold": int(df["units_sold"].sum()),
        "total_revenue": round(float(df["revenue"].sum()), 2),
        "total_profit": round(float(df["profit"].sum()), 2),
        "average_profit_margin": round(
            float(df["profit_margin"].mean()) * 100, 2
        ),
        "top_product": str(product_demand.index[0]),
        "top_store": str(store_demand.index[0]),
        "top_category": str(category_demand.index[0]),
        "monthly_demand": monthly_demand.to_dict(),
    }
