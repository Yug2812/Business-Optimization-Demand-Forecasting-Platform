
from pathlib import Path

import pandas as pd


REQUIRED_COLUMNS = [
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

NUMERIC_COLUMNS = [
    "units_sold",
    "unit_price",
    "unit_cost",
    "inventory_level",
    "lead_time_days",
]


class DataValidationError(ValueError):
    """Raised when the demand dataset fails validation."""


def load_demand_data(file_path: str | Path) -> pd.DataFrame:
    """Load and validate retail demand data from a CSV file."""

    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    if path.suffix.lower() != ".csv":
        raise ValueError("Only CSV files are supported.")

    df = pd.read_csv(path)

    # Normalize column names.
    df.columns = df.columns.str.strip().str.lower()

    # Check required columns.
    missing_columns = [
        column for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]

    if missing_columns:
        raise DataValidationError(
            f"Missing required columns: {missing_columns}"
        )

    df = df[REQUIRED_COLUMNS].copy()

    # Check missing values.
    if df.isnull().any().any():
        missing = df.columns[df.isnull().any()].tolist()
        raise DataValidationError(
            f"Missing values detected in columns: {missing}"
        )

    # Convert and validate dates.
    try:
        df["date"] = pd.to_datetime(df["date"], errors="raise")
    except (ValueError, TypeError) as exc:
        raise DataValidationError("Invalid date values found.") from exc

    # Convert numeric columns.
    for column in NUMERIC_COLUMNS:
        try:
            df[column] = pd.to_numeric(df[column], errors="raise")
        except (ValueError, TypeError) as exc:
            raise DataValidationError(
                f"Column '{column}' must contain numeric values."
            ) from exc

    # Validate non-negative values.
    non_negative_columns = [
        "units_sold",
        "unit_price",
        "unit_cost",
        "inventory_level",
    ]

    for column in non_negative_columns:
        if (df[column] < 0).any():
            raise DataValidationError(
                f"Column '{column}' cannot contain negative values."
            )

    if (df["lead_time_days"] <= 0).any():
        raise DataValidationError(
            "Lead time must be greater than zero."
        )

    # Check duplicate store-product-date records.
    duplicate_columns = ["date", "store_id", "product_id"]

    if df.duplicated(subset=duplicate_columns).any():
        raise DataValidationError(
            "Duplicate date, store_id and product_id records detected."
        )

    # Validate text identifiers.
    text_columns = [
        "store_id",
        "product_id",
        "category",
        "region",
    ]

    for column in text_columns:
        df[column] = df[column].astype(str).str.strip()

        if df[column].eq("").any():
            raise DataValidationError(
                f"Empty values detected in '{column}'."
            )

    return df.sort_values(
        ["date", "store_id", "product_id"]
    ).reset_index(drop=True)


def get_data_summary(df: pd.DataFrame) -> dict:
    """Return a summary of the validated demand dataset."""

    return {
        "total_records": len(df),
        "unique_stores": df["store_id"].nunique(),
        "unique_products": df["product_id"].nunique(),
        "unique_categories": df["category"].nunique(),
        "date_range_start": str(df["date"].min().date()),
        "date_range_end": str(df["date"].max().date()),
        "total_units_sold": int(df["units_sold"].sum()),
        "total_revenue": round(
            (df["units_sold"] * df["unit_price"]).sum(), 2
        ),
    }
