
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import plotly.express as px
import streamlit as st

from src.data_ingestion.load_data import load_demand_data
from src.preprocessing.preprocess import preprocess_demand_data
from src.forecasting.train import train_forecasting_models
from src.forecasting.future import generate_future_forecast
from src.model_evaluation.metrics import rank_models

from src.inventory_optimization.forecast_inventory import (
    calculate_forecast_inventory_metrics,
)

from src.business_optimization.recommendations import (
    generate_business_recommendations,
)


DATA_PATH = ROOT / "data" / "sample" / "retail_demand_daily.csv"


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="DemandIQ | Business Optimization",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


# --------------------------------------------------
# CUSTOM THEME
# --------------------------------------------------

st.markdown(
    """
    <style>
    /* Main application background and default text */
    .stApp,
    [data-testid="stAppViewContainer"],
    [data-testid="stMain"] {
        background-color: #0b1120;
        color: #e5e7eb;
    }

    /* Keep Streamlit's top header dark instead of white */
    header[data-testid="stHeader"] {
        background: #0b1120 !important;
        border-bottom: 1px solid #263449;
    }

    [data-testid="stToolbar"] {
        background: #0b1120 !important;
    }

    /* Sidebar surface and readable text */
    [data-testid="stSidebar"] {
        background: #111827 !important;
        border-right: 1px solid #263449;
    }

    [data-testid="stSidebar"] > div:first-child {
        background: #111827 !important;
    }

    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] span,
    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3 {
        color: #e5e7eb !important;
    }

    [data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {
        color: #aab6c8 !important;
    }

    /* Sidebar select boxes */
    [data-testid="stSidebar"] [data-baseweb="select"] > div {
        background: #1e293b !important;
        border: 1px solid #475569 !important;
        color: #f8fafc !important;
    }

    [data-testid="stSidebar"] [data-baseweb="select"] input,
    [data-testid="stSidebar"] [data-baseweb="select"] div {
        color: #f8fafc;
    }

    /* Sidebar buttons */
    [data-testid="stSidebar"] .stButton button {
        background: #14b8a6 !important;
        color: #06201d !important;
        border: 1px solid #2dd4bf !important;
        font-weight: 600;
    }

    [data-testid="stSidebar"] .stButton button:hover {
        background: #2dd4bf !important;
        border-color: #5eead4 !important;
    }

    /* High-contrast sidebar collapse/expand controls.
       These selectors cover common Streamlit versions. */
    [data-testid="stSidebarCollapseButton"] button,
    [data-testid="stSidebarCollapsedControl"] button,
    [data-testid="stHeader"] button {
        background: #1e293b !important;
        color: #f8fafc !important;
        border: 1px solid #64748b !important;
        border-radius: 8px !important;
        opacity: 1 !important;
    }

    [data-testid="stSidebarCollapseButton"] button svg,
    [data-testid="stSidebarCollapsedControl"] button svg,
    [data-testid="stHeader"] button svg {
        fill: #f8fafc !important;
        color: #f8fafc !important;
        stroke: #f8fafc !important;
    }

    [data-testid="stSidebarCollapseButton"] button:hover,
    [data-testid="stSidebarCollapsedControl"] button:hover,
    [data-testid="stHeader"] button:hover {
        background: #334155 !important;
        border-color: #2dd4bf !important;
    }

    /* Metric cards */
    [data-testid="stMetric"] {
        background: #172033;
        border: 1px solid #263449;
        padding: 16px;
        border-radius: 12px;
    }

    [data-testid="stMetricLabel"] {
        color: #aab6c8 !important;
    }

    [data-testid="stMetricValue"] {
        color: #f8fafc !important;
    }

    h1, h2, h3 {
        color: #f8fafc !important;
    }

    .subtitle {
        color: #b6c2d2;
        font-size: 15px;
    }

    div[data-testid="stDataFrame"] {
        border: 1px solid #334155;
        border-radius: 10px;
    }

    /* Improve contrast for dividers and general captions */
    hr {
        border-color: #334155 !important;
    }

    [data-testid="stCaptionContainer"] p {
        color: #aab6c8;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------
# DATA LOADING AND CACHING
# --------------------------------------------------

@st.cache_data
def get_data():
    raw = load_demand_data(DATA_PATH)
    return preprocess_demand_data(raw)


@st.cache_resource
def get_forecast():
    raw = load_demand_data(DATA_PATH)
    return train_forecasting_models(raw)


@st.cache_data
def get_future_forecast():
    raw = load_demand_data(DATA_PATH)
    return generate_future_forecast(raw, horizon=30)


@st.cache_data
def get_inventory():
    raw = load_demand_data(DATA_PATH)
    future = generate_future_forecast(raw, horizon=30)

    return calculate_forecast_inventory_metrics(
        raw,
        future,
    )


@st.cache_data
def get_business_recommendations():

    raw = load_demand_data(DATA_PATH)

    future = generate_future_forecast(
        raw,
        horizon=30,
    )

    inventory = calculate_forecast_inventory_metrics(
        raw,
        future,
    )

    # Keep the column name expected by the
    # existing business recommendation module.
    inventory = inventory.rename(
        columns={
            "avg_daily_demand": "average_daily_demand"
        }
    )

    products = raw[
        ["product_id", "unit_price", "unit_cost"]
    ].drop_duplicates()

    return generate_business_recommendations(
        inventory,
        products,
    )


def format_currency(value):
    return f"₹{value:,.0f}"


# --------------------------------------------------
# LOAD APPLICATION DATA
# --------------------------------------------------

try:
    with st.spinner("Loading DemandIQ analytics..."):

        df = get_data()

        forecast_result = get_forecast()

        future_forecast = get_future_forecast()

        inventory = get_inventory()

        business = get_business_recommendations()

except Exception as error:
    st.error(f"Unable to load dashboard data: {error}")
    st.exception(error)
    st.stop()


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.title("DemandIQ")

st.sidebar.caption(
    "Business Optimization Platform"
)

st.sidebar.divider()

store_options = ["All Stores"] + sorted(
    df["store_id"].unique().tolist()
)

product_options = ["All Products"] + sorted(
    df["product_id"].unique().tolist()
)

selected_store = st.sidebar.selectbox(
    "Select Store",
    store_options,
)

selected_product = st.sidebar.selectbox(
    "Select Product",
    product_options,
)

st.sidebar.divider()

st.sidebar.caption(
    "Data source: Simulated retail demand dataset"
)

st.sidebar.caption(
    "Historical period: January 2025 – June 2026"
)

st.sidebar.caption(
    "Forecast horizon: 30 days"
)

if st.sidebar.button("Refresh dashboard"):

    st.cache_data.clear()
    st.cache_resource.clear()

    st.rerun()


# --------------------------------------------------
# APPLY FILTERS
# --------------------------------------------------

filtered = df.copy()

forecast_predictions = forecast_result[
    "predictions"
].copy()

future_view = future_forecast.copy()

inventory_view = inventory.copy()

recommendation_view = pd.DataFrame(
    business["recommendations"]
)


def apply_filters(data):

    result = data.copy()

    if selected_store != "All Stores":
        result = result[
            result["store_id"] == selected_store
        ]

    if selected_product != "All Products":
        result = result[
            result["product_id"] == selected_product
        ]

    return result


filtered = apply_filters(filtered)

forecast_predictions = apply_filters(
    forecast_predictions
)

future_view = apply_filters(future_view)

inventory_view = apply_filters(inventory_view)

recommendation_view = apply_filters(
    recommendation_view
)


# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.title(
    "Demand Forecasting & Business Optimization"
)

st.markdown(
    """
    <p class="subtitle">
    Demand intelligence, predictive analytics,
    forecasting and inventory decision support
    </p>
    """,
    unsafe_allow_html=True,
)

st.divider()


# --------------------------------------------------
# BUSINESS PERFORMANCE
# --------------------------------------------------

total_revenue = float(
    filtered["revenue"].sum()
)

total_profit = float(
    filtered["profit"].sum()
)

total_units = int(
    filtered["units_sold"].sum()
)

average_margin = (
    total_profit / total_revenue * 100
    if total_revenue > 0
    else 0
)

st.subheader("Business Performance")

k1, k2, k3, k4 = st.columns(4)

k1.metric(
    "Total Revenue",
    format_currency(total_revenue),
)

k2.metric(
    "Total Profit",
    format_currency(total_profit),
)

k3.metric(
    "Units Sold",
    f"{total_units:,}",
)

k4.metric(
    "Profit Margin",
    f"{average_margin:.2f}%",
)

st.divider()


# --------------------------------------------------
# DEMAND ANALYTICS
# --------------------------------------------------

st.subheader("Demand Analytics")

left, right = st.columns([1.7, 1])

with left:

    demand_trend = (
        filtered.groupby("date", as_index=False)
        .agg(units_sold=("units_sold", "sum"))
    )

    fig = px.line(
        demand_trend,
        x="date",
        y="units_sold",
        title="Historical Daily Demand",
        markers=False,
    )

    fig.update_traces(
        line=dict(color="#2dd4bf", width=2)
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0b1120",
        plot_bgcolor="#111827",
        margin=dict(l=15, r=15, t=50, b=15),
        xaxis_title="Date",
        yaxis_title="Units Sold",
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
    )


with right:

    product_demand = (
        filtered.groupby("product_id", as_index=False)
        .agg(units_sold=("units_sold", "sum"))
        .sort_values("units_sold", ascending=False)
    )

    fig = px.bar(
        product_demand,
        x="product_id",
        y="units_sold",
        title="Demand by Product",
        color="units_sold",
        color_continuous_scale="Teal",
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0b1120",
        plot_bgcolor="#111827",
        coloraxis_showscale=False,
        margin=dict(l=15, r=15, t=50, b=15),
        xaxis_title="Product",
        yaxis_title="Units Sold",
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
    )


# --------------------------------------------------
# MODEL EVALUATION
# --------------------------------------------------

st.divider()

st.subheader("Forecast Model Evaluation")

st.caption(
    "Chronological holdout evaluation. Test predictions use "
    "observed historical lag features for one-step-ahead evaluation."
)

model_comparison = rank_models(
    forecast_result["comparison"]
).reset_index()

st.dataframe(
    model_comparison,
    use_container_width=True,
    hide_index=True,
)

st.caption(
    f"Training records: {forecast_result['train_records']:,} | "
    f"Testing records: {forecast_result['test_records']:,} | "
    f"Split date: {forecast_result['split_date'].date()}"
)


if not forecast_predictions.empty:

    prediction_columns = {
        "units_sold": "Actual Demand",
        "baseline_prediction": "Naive Baseline",
        "random_forest_prediction": "Random Forest",
        "xgboost_prediction": "XGBoost",
    }

    available = [
        column
        for column in prediction_columns
        if column in forecast_predictions.columns
    ]

    prediction_chart_data = forecast_predictions[
        ["date"] + available
    ].copy()

    prediction_chart_data = (
        prediction_chart_data.groupby(
            "date",
            as_index=False,
        )[available].sum()
    )

    prediction_chart_data = prediction_chart_data.rename(
        columns=prediction_columns
    )

    prediction_long = prediction_chart_data.melt(
        id_vars="date",
        var_name="Series",
        value_name="Units",
    )

    fig = px.line(
        prediction_long,
        x="date",
        y="Units",
        color="Series",
        title="Actual vs Predicted Demand",
        color_discrete_sequence=[
            "#f8fafc",
            "#94a3b8",
            "#2dd4bf",
            "#818cf8",
        ],
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0b1120",
        plot_bgcolor="#111827",
        margin=dict(l=15, r=15, t=50, b=15),
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
    )

else:
    st.info(
        "No evaluation predictions match the selected filters."
    )


# --------------------------------------------------
# FUTURE DEMAND FORECAST
# --------------------------------------------------

st.divider()

st.subheader("30-Day Future Demand Forecast")

st.caption(
    "Recursive Random Forest forecasts. Each predicted day "
    "is used as an input when generating subsequent predictions."
)

if not future_view.empty:

    total_forecast_demand = float(
        future_view["forecasted_demand"].sum()
    )

    forecast_start = future_view["date"].min()

    forecast_end = future_view["date"].max()

    f1, f2, f3 = st.columns(3)

    f1.metric(
        "Total Forecast Demand",
        f"{total_forecast_demand:,.0f} units",
    )

    f2.metric(
        "Forecast Start",
        forecast_start.strftime("%d %b %Y"),
    )

    f3.metric(
        "Forecast End",
        forecast_end.strftime("%d %b %Y"),
    )

    future_trend = (
        future_view.groupby(
            "date",
            as_index=False,
        )
        .agg(
            forecasted_demand=(
                "forecasted_demand",
                "sum",
            )
        )
    )

    fig = px.line(
        future_trend,
        x="date",
        y="forecasted_demand",
        title="Next 30 Days Demand Forecast",
        markers=True,
    )

    fig.update_traces(
        line=dict(color="#818cf8", width=3)
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0b1120",
        plot_bgcolor="#111827",
        margin=dict(l=15, r=15, t=50, b=15),
        xaxis_title="Forecast Date",
        yaxis_title="Predicted Units",
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
    )

    with st.expander("View daily forecast records"):

        st.dataframe(
            future_view.sort_values(
                ["store_id", "product_id", "date"]
            ),
            use_container_width=True,
            hide_index=True,
        )

else:
    st.info(
        "No future forecasts match the selected filters."
    )


# --------------------------------------------------
# FORECAST-DRIVEN INVENTORY OPTIMIZATION
# --------------------------------------------------

st.divider()

st.subheader("Forecast-Driven Inventory Optimization")

stockout_count = int(
    (
        inventory_view["inventory_status"]
        == "Stockout Risk"
    ).sum()
)

healthy_count = int(
    (
        inventory_view["inventory_status"]
        == "Healthy"
    ).sum()
)

overstock_count = int(
    (
        inventory_view["inventory_status"]
        == "Overstock Risk"
    ).sum()
)

i1, i2, i3 = st.columns(3)

i1.metric(
    "Stockout Risks",
    stockout_count,
)

i2.metric(
    "Healthy Items",
    healthy_count,
)

i3.metric(
    "Overstock Risks",
    overstock_count,
)

inventory_columns = [
    "store_id",
    "product_id",
    "avg_daily_demand",
    "current_inventory",
    "lead_time_days",
    "expected_lead_time_demand",
    "safety_stock",
    "reorder_point",
    "target_stock",
    "days_of_cover",
    "reorder_quantity",
    "inventory_status",
]

st.dataframe(
    inventory_view[inventory_columns].round(2),
    use_container_width=True,
    hide_index=True,
)


if not inventory_view.empty:

    fig = px.bar(
        inventory_view,
        x="product_id",
        y="days_of_cover",
        color="inventory_status",
        facet_col="store_id",
        title="Inventory Coverage by Store and Product",
        color_discrete_map={
            "Stockout Risk": "#f87171",
            "Healthy": "#2dd4bf",
            "Overstock Risk": "#fbbf24",
        },
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0b1120",
        plot_bgcolor="#111827",
        margin=dict(l=15, r=15, t=60, b=15),
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
    )


# --------------------------------------------------
# BUSINESS RECOMMENDATIONS
# --------------------------------------------------

st.divider()

st.subheader("Business Recommendations")

stockout_recommendations = (
    recommendation_view[
        recommendation_view["priority"] == "High"
    ]
    if not recommendation_view.empty
    else recommendation_view
)

if not stockout_recommendations.empty:

    st.warning(
        f"{len(stockout_recommendations)} store-product "
        "combinations require replenishment review."
    )

    st.dataframe(
        stockout_recommendations,
        use_container_width=True,
        hide_index=True,
    )

else:

    st.success(
        "No stockout-risk items match the current filters."
    )


actionable_value = (
    float(
        recommendation_view[
            "recommended_order_value"
        ].sum()
    )
    if not recommendation_view.empty
    else 0
)

st.metric(
    "Estimated Actionable Replenishment Cost",
    format_currency(actionable_value),
)


# --------------------------------------------------
# METHODOLOGY AND DISCLAIMER
# --------------------------------------------------

st.divider()

st.subheader("Methodology")

st.markdown(
    """
    - **Forecasting:** Random Forest recursive multi-step
      demand prediction.
    - **Inventory planning:** Forecasted lead-time demand,
      historical demand variability and safety stock.
    - **Service-level assumption:** Z-score of 1.65,
      approximately 95% under the normal-distribution assumption.
    - **Replenishment:** Target stock based on the 30-day
      forecast horizon plus safety stock.
    - **Business decisions:** Recommended purchase quantities
      and estimated replenishment cost.
    """
)

st.caption(
    "Demonstration project using synthetic retail demand data. "
    "Forecasts and inventory recommendations are estimates, "
    "not production performance guarantees. Review recommendations "
    "before making purchasing decisions."
)


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "DemandIQ | Business Optimization & Demand Forecasting Platform "
    "| Built with Python, Streamlit, Scikit-learn, XGBoost and Plotly"
)
