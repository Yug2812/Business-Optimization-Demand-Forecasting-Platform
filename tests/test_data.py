
from pathlib import Path

import pandas as pd
import pytest

from src.data_ingestion.load_data import (
    DataValidationError,
    get_data_summary,
    load_demand_data,
)

from src.preprocessing.preprocess import (
    aggregate_monthly_demand,
    preprocess_demand_data,
)
from src.exploratory_analysis.analysis import get_demand_insights


DATA_PATH = Path("data/sample/retail_demand.csv")


def test_load_demand_data():
    df = load_demand_data(DATA_PATH)

    assert not df.empty
    assert "date" in df.columns
    assert "units_sold" in df.columns
    assert df["units_sold"].ge(0).all()


def test_data_summary():
    df = load_demand_data(DATA_PATH)
    summary = get_data_summary(df)

    assert summary["total_records"] == len(df)
    assert summary["unique_stores"] > 0
    assert summary["unique_products"] > 0
    assert summary["total_revenue"] > 0


def test_missing_column_raises_error(tmp_path):
    invalid_file = tmp_path / "invalid.csv"

    pd.DataFrame({
        "date": ["2026-01-01"],
        "store_id": ["S001"],
    }).to_csv(invalid_file, index=False)

    with pytest.raises(DataValidationError):
        load_demand_data(invalid_file)


def test_duplicate_records_raise_error(tmp_path):
    duplicate_file = tmp_path / "duplicate.csv"

    row = {
        "date": "2026-01-01",
        "store_id": "S001",
        "product_id": "P001",
        "category": "Electronics",
        "region": "West",
        "units_sold": 12,
        "unit_price": 15000,
        "unit_cost": 11000,
        "inventory_level": 85,
        "lead_time_days": 7,
    }

    pd.DataFrame([row, row]).to_csv(
        duplicate_file, index=False
    )

    with pytest.raises(DataValidationError):
        load_demand_data(duplicate_file)
def test_preprocessing_calculates_business_metrics():
    raw = load_demand_data(DATA_PATH)
    df = preprocess_demand_data(raw)

    assert "revenue" in df.columns
    assert "cost" in df.columns
    assert "profit" in df.columns
    assert "profit_margin" in df.columns

    assert (df["profit"] == df["revenue"] - df["cost"]).all()


def test_monthly_aggregation():
    raw = load_demand_data(DATA_PATH)
    processed = preprocess_demand_data(raw)
    monthly = aggregate_monthly_demand(processed)

    assert len(monthly) == 48
    assert monthly["date"].nunique() == 6


def test_demand_insights():
    raw = load_demand_data(DATA_PATH)
    processed = preprocess_demand_data(raw)
    insights = get_demand_insights(processed)

    assert insights["total_units_sold"] == 978
    assert insights["total_revenue"] == 4181900
    assert insights["top_product"] in ["P001", "P002", "P003", "P004"]
