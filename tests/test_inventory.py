
import pandas as pd
import pytest

from src.inventory_optimization.inventory import (
    calculate_inventory_metrics,
)

from src.business_optimization.recommendations import (
    generate_business_recommendations,
)

def create_inventory_data():
    dates = pd.date_range("2026-01-01", periods=30, freq="D")

    return pd.DataFrame({
        "date": dates,
        "store_id": ["S001"] * 30,
        "product_id": ["P001"] * 30,
        "units_sold": [10] * 30,
        "inventory_level": [20] * 30,
        "lead_time_days": [5] * 30,
    })


def test_inventory_metrics():
    df = create_inventory_data()

    result = calculate_inventory_metrics(df)

    assert len(result) == 1
    assert result.iloc[0]["average_daily_demand"] == 10
    assert result.iloc[0]["current_inventory"] == 20
    assert result.iloc[0]["reorder_point"] > 0
    assert result.iloc[0]["reorder_quantity"] > 0


def test_stockout_risk_detection():
    df = create_inventory_data()
    df["inventory_level"] = 5

    result = calculate_inventory_metrics(df)

    assert result.iloc[0]["inventory_status"] == "Stockout Risk"


def test_empty_dataset_rejected():
    df = create_inventory_data().iloc[0:0]

    with pytest.raises(ValueError):
        calculate_inventory_metrics(df)


def test_invalid_forecast_horizon_rejected():
    df = create_inventory_data()

    with pytest.raises(ValueError):
        calculate_inventory_metrics(df, forecast_days=0)
def test_business_recommendations():
    inventory = calculate_inventory_metrics(
        create_inventory_data()
    )

    products = pd.DataFrame({
        "product_id": ["P001"],
        "unit_price": [15000],
        "unit_cost": [11000],
    })

    result = generate_business_recommendations(
        inventory,
        products,
    )

    assert result["total_combinations"] == 1
    assert result["stockout_risk_count"] == 1
    assert len(result["recommendations"]) == 1


def test_missing_product_pricing_rejected():
    inventory = calculate_inventory_metrics(
        create_inventory_data()
    )

    products = pd.DataFrame({
        "product_id": ["P001"],
        "unit_price": [15000],
    })

    with pytest.raises(ValueError):
        generate_business_recommendations(
            inventory,
            products,
        )
