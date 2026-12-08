
import pandas as pd


def rank_models(comparison: pd.DataFrame) -> pd.DataFrame:
    """Rank models by RMSE, then MAE."""

    required = ["MAE", "RMSE", "MAPE"]

    missing = [
        column for column in required
        if column not in comparison.columns
    ]

    if missing:
        raise ValueError(f"Missing metric columns: {missing}")

    ranked = comparison.sort_values(
        by=["RMSE", "MAE"],
        ascending=True,
    ).copy()

    ranked.insert(
        0,
        "Rank",
        range(1, len(ranked) + 1),
    )

    return ranked
