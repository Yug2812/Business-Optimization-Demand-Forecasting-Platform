
from pathlib import Path

import numpy as np
import pandas as pd


def generate_retail_demand(
    output_path: str = "data/sample/retail_demand_daily.csv",
    seed: int = 42,
) -> pd.DataFrame:
    """Generate reproducible daily retail demand data."""

    rng = np.random.default_rng(seed)

    products = {
        "P001": {
            "category": "Electronics",
            "price": 15000,
            "cost": 11000,
            "base_demand": 12,
            "lead_time": 7,
        },
        "P002": {
            "category": "Furniture",
            "price": 7500,
            "cost": 5000,
            "base_demand": 8,
            "lead_time": 5,
        },
        "P003": {
            "category": "Office",
            "price": 500,
            "cost": 250,
            "base_demand": 25,
            "lead_time": 3,
        },
        "P004": {
            "category": "Accessories",
            "price": 1200,
            "cost": 650,
            "base_demand": 18,
            "lead_time": 4,
        },
    }

    stores = {
        "S001": {"region": "West", "factor": 1.15},
        "S002": {"region": "North", "factor": 0.95},
    }

    dates = pd.date_range(
        start="2025-01-01",
        end="2026-06-30",
        freq="D",
    )

    records = []

    for store_id, store in stores.items():
        for product_id, product in products.items():

            inventory = 100

            for day_number, date in enumerate(dates):

                weekly_factor = (
                    1.15 if date.day_of_week in [4, 5] else 0.90
                )

                annual_factor = (
                    1 + 0.12 * np.sin(
                        2 * np.pi * date.day_of_year / 365.25
                    )
                )

                trend_factor = 1 + 0.0005 * day_number

                expected_demand = (
                    product["base_demand"]
                    * store["factor"]
                    * weekly_factor
                    * annual_factor
                    * trend_factor
                )

                units_sold = max(
                    0,
                    int(round(rng.poisson(expected_demand))),
                )

                inventory = max(
                    0,
                    inventory - units_sold,
                )

                # Periodic replenishment simulation.
                if inventory < 35:
                    inventory += int(
                        rng.integers(70, 121)
                    )

                records.append({
                    "date": date,
                    "store_id": store_id,
                    "product_id": product_id,
                    "category": product["category"],
                    "region": store["region"],
                    "units_sold": units_sold,
                    "unit_price": product["price"],
                    "unit_cost": product["cost"],
                    "inventory_level": inventory,
                    "lead_time_days": product["lead_time"],
                })

    df = pd.DataFrame(records)

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)

    return df


if __name__ == "__main__":
    data = generate_retail_demand()

    print("Synthetic dataset generated successfully.")
    print(f"Total records: {len(data):,}")
    print(f"Unique stores: {data['store_id'].nunique()}")
    print(f"Unique products: {data['product_id'].nunique()}")
    print(
        f"Date range: {data['date'].min().date()} "
        f"to {data['date'].max().date()}"
    )
    print(f"Total units sold: {data['units_sold'].sum():,}")
