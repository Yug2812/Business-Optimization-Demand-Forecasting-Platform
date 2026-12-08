
import pandas as pd
import pytest
from src.forecasting.future import generate_future_forecast

from src.feature_engineering.features import create_demand_features
from src.forecasting.train import evaluate_predictions
from src.model_evaluation.metrics import rank_models

def test_feature_generation():
    dates = pd.date_range("2025-01-01", periods=30, freq="D")

    df = pd.DataFrame({
        "date": list(dates) * 2,
        "store_id": ["S001"] * 30 + ["S002"] * 30,
        "product_id": ["P001"] * 60,
        "units_sold": list(range(1, 31)) * 2,
    })

    result = create_demand_features(df)

    assert "lag_1" in result.columns
    assert "lag_7" in result.columns
    assert "lag_14" in result.columns
    assert "rolling_mean_7" in result.columns
    assert "rolling_mean_14" in result.columns

    assert result.notna().all().all()


def test_lag_feature_uses_previous_observation():
    dates = pd.date_range("2025-01-01", periods=20, freq="D")

    df = pd.DataFrame({
        "date": dates,
        "store_id": ["S001"] * 20,
        "product_id": ["P001"] * 20,
        "units_sold": list(range(1, 21)),
    })

    result = create_demand_features(df)

    first_row = result.iloc[0]

    assert first_row["units_sold"] == 15
    assert first_row["lag_1"] == 14
    assert first_row["lag_7"] == 8


def test_duplicate_dates_are_rejected():
    df = pd.DataFrame({
        "date": ["2025-01-01", "2025-01-01"],
        "store_id": ["S001", "S001"],
        "product_id": ["P001", "P001"],
        "units_sold": [10, 12],
    })

    with pytest.raises(ValueError):
        create_demand_features(df)
def test_evaluate_predictions():
    actual = [10, 20, 30, 40]
    predicted = [12, 18, 29, 41]

    metrics = evaluate_predictions(actual, predicted)

    assert metrics["MAE"] == 1.5
    assert metrics["RMSE"] > 0
    assert metrics["MAPE"] > 0


def test_rank_models():
    comparison = pd.DataFrame(
        {
            "MAE": [3.0, 1.0, 2.0],
            "RMSE": [4.0, 2.0, 3.0],
            "MAPE": [10.0, 5.0, 7.0],
        },
        index=["Model A", "Model B", "Model C"],
    )

    ranked = rank_models(comparison)

    assert ranked.index[0] == "Model B"
    assert ranked.iloc[0]["Rank"] == 1

def test_future_forecast_generates_expected_records():
    dates = pd.date_range("2025-01-01", periods=40, freq="D")

    df = pd.DataFrame({
        "date": list(dates) * 2,
        "store_id": ["S001"] * 40 + ["S002"] * 40,
        "product_id": ["P001"] * 80,
        "units_sold": list(range(10, 50)) * 2,
    })

    result = generate_future_forecast(df, horizon=7)

    assert len(result) == 14
    assert result["store_id"].nunique() == 2
    assert result["forecasted_demand"].ge(0).all()


def test_future_forecast_rejects_invalid_horizon():
    dates = pd.date_range("2025-01-01", periods=30, freq="D")

    df = pd.DataFrame({
        "date": dates,
        "store_id": ["S001"] * 30,
        "product_id": ["P001"] * 30,
        "units_sold": [10] * 30,
    })

    with pytest.raises(ValueError):
        generate_future_forecast(df, horizon=0)

