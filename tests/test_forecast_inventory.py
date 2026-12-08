
import pandas as pd
import pytest

from src.inventory_optimization.forecast_inventory import (
    calculate_forecast_inventory_metrics,
)


def test_forecast_inventory_calculates_metrics():

    dates = pd.date_range("2026-01-01", periods=20, freq="D")

    historical = pd.DataFrame({
        "date": dates,
        "store_id": ["S001"] * 20,
        "product_id": ["P001"] * 20,
        "units_sold": [10] * 20,
        "inventory_level": [100] * 20,
        "lead_time_days": [5] * 20,
    })

    future_dates = pd.date_range(
        "2026-01-21",
        periods=30,
        freq="D",
    )

    forecast = pd.DataFrame({
        "date": future_dates,
        "store_id": ["S001"] * 30,
        "product_id": ["P001"] * 30,
        "forecasted_demand": [12] * 30,
    })

    result = calculate_forecast_inventory_metrics(
        historical,
        forecast,
    )

    assert len(result) == 1
    assert result.iloc[0]["expected_lead_time_demand"] == 60
    assert result.iloc[0]["forecast_horizon_demand"] == 360
    assert result.iloc[0]["lead_time_days"] == 5
    assert result.iloc[0]["reorder_quantity"] >= 0


def test_forecast_inventory_rejects_empty_data():

    with pytest.raises(ValueError):
        calculate_forecast_inventory_metrics(
            pd.DataFrame(),
            pd.DataFrame(),
        )


def test_forecast_inventory_rejects_invalid_service_level():

    with pytest.raises(ValueError):
        calculate_forecast_inventory_metrics(
            pd.DataFrame({"date": []}),
            pd.DataFrame({"date": []}),
            service_level_z=0,
        )
