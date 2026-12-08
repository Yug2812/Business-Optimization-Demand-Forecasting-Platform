
import pandas as pd


def generate_business_recommendations(
    inventory: pd.DataFrame,
    product_data: pd.DataFrame,
) -> dict:
    """Generate inventory and business optimization recommendations."""

    required_inventory = [
        "store_id",
        "product_id",
        "current_inventory",
        "reorder_point",
        "reorder_quantity",
        "inventory_status",
        "days_of_cover",
    ]

    required_products = [
        "product_id",
        "unit_price",
        "unit_cost",
    ]

    if inventory.empty or product_data.empty:
        raise ValueError("Input datasets cannot be empty.")

    for column in required_inventory:
        if column not in inventory.columns:
            raise ValueError(f"Missing inventory column: {column}")

    for column in required_products:
        if column not in product_data.columns:
            raise ValueError(f"Missing product column: {column}")

    if product_data["product_id"].duplicated().any():
        raise ValueError("Product data must have unique product IDs.")

    if (product_data[["unit_price", "unit_cost"]] < 0).any().any():
        raise ValueError("Product prices and costs cannot be negative.")

    merged = inventory.merge(
        product_data[required_products],
        on="product_id",
        how="left",
        validate="many_to_one",
    )

    if merged[["unit_price", "unit_cost"]].isnull().any().any():
        raise ValueError("Missing product pricing information.")

    # Only stockout-risk products receive an actionable order quantity.
    merged["actionable_order_quantity"] = merged[
        "reorder_quantity"
    ].where(
        merged["inventory_status"] == "Stockout Risk",
        0,
    )

    # Calculate estimated purchase cost using unit cost.
    merged["recommended_order_value"] = (
        merged["actionable_order_quantity"] * merged["unit_cost"]
    )

    # Estimate the current inventory value.
    merged["current_inventory_value"] = (
        merged["current_inventory"] * merged["unit_cost"]
    )

    # Assign business priority.
    merged["priority"] = merged["inventory_status"].map({
        "Stockout Risk": "High",
        "Overstock Risk": "Review",
        "Healthy": "Normal",
    }).fillna("Review")

    # Sort urgent items first.
    priority_order = {
        "High": 1,
        "Review": 2,
        "Normal": 3,
    }

    merged["_priority_order"] = merged["priority"].map(
        priority_order
    )

    merged = merged.sort_values(
        ["_priority_order", "days_of_cover"],
        ascending=[True, True],
    ).drop(columns="_priority_order").reset_index(drop=True)

    # Separate inventory categories.
    stockout_items = merged[
        merged["inventory_status"] == "Stockout Risk"
    ]

    overstock_items = merged[
        merged["inventory_status"] == "Overstock Risk"
    ]

    healthy_items = merged[
        merged["inventory_status"] == "Healthy"
    ]

    recommendations = []

    for _, row in merged.iterrows():

        if row["inventory_status"] == "Stockout Risk":
            action = (
                f"Prioritize replenishment of {row['product_id']} "
                f"at {row['store_id']}. Suggested quantity: "
                f"{int(row['actionable_order_quantity'])} units."
            )

        elif row["inventory_status"] == "Overstock Risk":
            action = (
                f"Review purchasing for {row['product_id']} "
                f"at {row['store_id']} to avoid excess inventory."
            )

        else:
            action = (
                f"Maintain current replenishment policy for "
                f"{row['product_id']} at {row['store_id']}."
            )

        recommendations.append({
            "store_id": row["store_id"],
            "product_id": row["product_id"],
            "priority": row["priority"],
            "action": action,
            "recommended_order_quantity": int(
                row["actionable_order_quantity"]
            ),
            "recommended_order_value": round(
                float(row["recommended_order_value"]), 2
            ),
        })

    return {
        "total_combinations": len(merged),
        "stockout_risk_count": len(stockout_items),
        "overstock_risk_count": len(overstock_items),
        "healthy_count": len(healthy_items),

        # Only stockout-risk items contribute to this amount.
        "total_recommended_order_value": round(
            float(merged["recommended_order_value"].sum()), 2
        ),

        "stockout_replenishment_value": round(
            float(stockout_items["recommended_order_value"].sum()), 2
        ),

        "inventory_value": round(
            float(merged["current_inventory_value"].sum()), 2
        ),

        "recommendations": recommendations,
        "details": merged,
    }
