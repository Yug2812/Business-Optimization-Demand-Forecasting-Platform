
# DemandIQ – Business Optimization & Demand Forecasting Platform

An end-to-end retail demand forecasting and inventory optimization platform built using Python, Machine Learning, SQL and Streamlit.

DemandIQ analyzes historical retail demand, predicts future product demand, identifies inventory risks and generates data-driven replenishment recommendations to support better business decisions.

---

## Project Overview

Retail businesses need to balance product availability with inventory costs. Poor demand forecasting can result in stockouts, excess inventory and inefficient purchasing decisions.

DemandIQ addresses this challenge through a data-driven workflow that combines:

- Retail demand analysis
- Data preprocessing and feature engineering
- Machine learning-based demand forecasting
- Recursive 30-day future demand prediction
- Forecast-driven inventory optimization
- Safety stock and reorder point calculations
- Business recommendations and replenishment cost estimation
- Interactive analytics dashboard

The project uses a synthetic retail dataset for demonstration and experimentation.

---

## Live Demo

**[Launch DemandIQ Dashboard](https://business-optimization-demand-forecasting-platform-jnw9unnwa2qz.streamlit.app/)**

Explore interactive demand forecasting, model evaluation, inventory optimization, and business recommendations.

---

## Key Features

### 1. Data Ingestion and Validation
- Load retail demand data from CSV files.
- Validate required columns and data types.
- Detect missing values and duplicate records.
- Validate inventory, demand and lead-time information.

### 2. Data Preprocessing and Exploratory Analysis
- Calculate revenue, cost and profit.
- Calculate profit margins.
- Extract calendar features.
- Aggregate demand by month, store and product.
- Identify high-demand products, stores and categories.

### 3. Demand Forecasting

Implemented forecasting approaches:

| Model | Purpose |
|---|---|
| Naive Baseline | Reference forecasting model |
| Random Forest | Machine learning demand prediction |
| XGBoost | Gradient boosting demand prediction |

Evaluation metrics:
- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- Mean Absolute Percentage Error (MAPE)

Models are evaluated using a chronological train-test split to avoid randomly mixing future and historical observations.

### 4. Future Demand Forecasting

The platform generates recursive 30-day demand forecasts using Random Forest.

- Forecast demand for each store-product combination.
- Generate daily future predictions.
- Use previous predictions as inputs for subsequent forecast steps.
- Aggregate predicted demand by product, store and date.

### 5. Forecast-Driven Inventory Optimization

Inventory recommendations use predicted future demand rather than relying exclusively on historical average demand.

Implemented calculations include:

- Expected lead-time demand
- Historical demand variability
- Safety stock
- Reorder point
- Target stock
- Days of inventory coverage
- Recommended reorder quantity

Inventory categories:
- Stockout Risk
- Healthy
- Overstock Risk

The safety-stock calculation uses a configurable Z-score, with 1.65 as the default assumption.

### 6. Business Recommendations

The recommendation engine combines inventory requirements and product pricing to generate:

- Prioritized replenishment recommendations
- Recommended purchase quantities
- Estimated replenishment costs
- Current inventory valuation

### 7. Interactive Streamlit Dashboard

The dashboard provides:

- Business performance KPIs
- Historical demand analytics
- Product-level demand analysis
- Forecast model comparison
- Actual versus predicted demand
- 30-day future demand forecast
- Forecast-driven inventory analysis
- Inventory coverage visualization
- Business recommendations
- Store and product filters

---

## 8.System Architecture

The following diagram illustrates the end-to-end workflow, from retail demand data ingestion to forecasting, inventory optimization, and business recommendations.

```mermaid
flowchart TD
    A["Synthetic Retail Demand CSV"] --> B["Data Ingestion and Validation"]
    B --> C["Preprocessing"]
    C --> D["Feature Engineering"]
    D --> E["Forecasting Models"]
    E --> F["Model Evaluation"]
    E --> G["30-Day Recursive Forecast"]
    G --> H["Forecast-Driven Inventory Optimization"]
    H --> I["Business Recommendations"]
    F --> J["Streamlit Dashboard"]
    G --> J
    H --> J
    I --> J
```

See [architecture documentation](docs/architecture.md) for the Mermaid source.


## 9. Dashboard Screenshots

### 1. Dashboard Overview
![Dashboard Overview](docs/images/dashboard-overview.png)

### 2. Demand Analytics
![Demand Analytics](docs/images/demand-analytics.png)

### 3. Forecast Model Evaluation
![Forecast Model Evaluation](docs/images/model-evaluation.png)

### 4. 30-Day Future Demand Forecast
![Future Demand Forecast](docs/images/future-demand-forecast.png)

### 5. Forecast-Driven Inventory Optimization
![Inventory Optimization](docs/images/inventory-optimization.png)

### 6. Inventory Coverage Analysis
![Inventory Coverage](docs/images/inventory-coverage.png)

### 7. Business Recommendations
![Business Recommendations](docs/images/business-recommendations.png)

### 8. Methodology
![Methodology](docs/images/methodology.png)


## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Analysis | Pandas, NumPy |
| Machine Learning | Scikit-learn, XGBoost |
| Visualization | Plotly |
| Dashboard | Streamlit |
| Database | PostgreSQL |
| SQL | SQL queries and schema |
| Testing | Pytest |
| Environment | Python Virtual Environment |
| Version Control | Git, GitHub |

---

## Project Architecture

```text
                Retail Demand Dataset
                         |
                         v
                 Data Ingestion
                         |
                         v
                Data Validation
                         |
                         v
                Data Preprocessing
                         |
                         v
               Exploratory Analysis
                         |
                         v
                Feature Engineering
                         |
                         v
                Demand Forecasting
                 /             \
                v               v
        Model Evaluation   Future Forecasting
                                |
                                v
                    Forecast-Driven Inventory
                                |
                                v
                    Safety Stock & Reorder
                                |
                                v
                     Business Recommendations
                                |
                                v
                     Streamlit Dashboard
```

---

## Dataset

The project includes a synthetic retail demand dataset with:

| Attribute | Description |
|---|---|
| Date | Daily transaction date |
| Store ID | Retail store identifier |
| Product ID | Product identifier |
| Category | Product category |
| Region | Store region |
| Units Sold | Daily product demand |
| Unit Price | Selling price per unit |
| Unit Cost | Cost per unit |
| Inventory Level | Recorded inventory |
| Lead Time Days | Supplier replenishment lead time |

### Sample Dataset Statistics

- Historical period: January 2025 – June 2026
- Daily records: 4,368
- Stores: 2
- Products: 4
- Store-product combinations: 8

**Note:** The dataset is synthetically generated. Results are intended for demonstration and technical evaluation, not as evidence of real-world business performance.

---

## Forecasting Results

The initial chronological holdout evaluation produced the following results:

| Model | MAE | RMSE | MAPE |
|---|---:|---:|---:|
| Random Forest | 4.038 | 5.136 | 23.66% |
| XGBoost | 4.055 | 5.201 | 23.31% |
| Naive Baseline | 5.790 | 7.599 | 31.75% |

Random Forest achieved the lowest MAE and RMSE in this evaluation, while XGBoost achieved the lowest MAPE.

These results are specific to the synthetic dataset and evaluation setup.

The holdout evaluation uses observed historical lag features for one-step-ahead predictions. The separate future forecasting module uses recursive predictions for its 30-day horizon.

---

## Inventory Optimization Methodology

The inventory module uses the following concepts:

**Expected Lead-Time Demand**

Sum of predicted demand over the supplier lead-time period.

**Safety Stock**

Based on historical daily demand variability and the selected service-level Z-score.

**Reorder Point**

Expected lead-time demand plus safety stock.

**Target Stock**

Forecasted demand over the 30-day planning horizon plus safety stock.

**Recommended Reorder Quantity**

The quantity required to bring current inventory up to the calculated target stock.

These calculations are simplified planning assumptions. Actual inventory decisions may also require supplier constraints, outstanding purchase orders, demand uncertainty and holding costs.

---

## Project Structure

```text
Business-Optimization-Demand-Forecasting-Platform/
│
├── dashboard/
│   └── app.py
│
├── config/
│   └── config.yaml
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── sample/
│       ├── retail_demand.csv
│       └── retail_demand_daily.csv
│
├── docs/
│
├── models/
│
├── notebooks/
│
├── reports/
│
├── sql/
│   ├── queries/
│   │   └── demand_analysis.sql
│   └── schema/
│       └── create_tables.sql
│
├── src/
│   ├── data_ingestion/
│   │   ├── load_data.py
│   │   └── generate_sample_data.py
│   │
│   ├── preprocessing/
│   │   └── preprocess.py
│   │
│   ├── exploratory_analysis/
│   │   └── analysis.py
│   │
│   ├── feature_engineering/
│   │   └── features.py
│   │
│   ├── forecasting/
│   │   ├── train.py
│   │   └── future.py
│   │
│   ├── model_evaluation/
│   │   └── metrics.py
│   │
│   ├── inventory_optimization/
│   │   ├── inventory.py
│   │   └── forecast_inventory.py
│   │
│   ├── business_optimization/
│   │   └── recommendations.py
│   │
│   └── utils/
│
├── tests/
│   ├── test_data.py
│   ├── test_forecasting.py
│   ├── test_inventory.py
│   └── test_forecast_inventory.py
│
├── main.py
├── requirements.txt
├── pytest.ini
├── .gitignore
└── README.md
```

---

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/Yug2812/Business-Optimization-Demand-Forecasting-Platform.git

cd Business-Optimization-Demand-Forecasting-Platform
```

### 2. Create a virtual environment

```bash
python3 -m venv .venv
```

### 3. Activate the environment

macOS / Linux:

```bash
source .venv/bin/activate
```

Windows:

```bash
.venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 5. Generate sample data (optional)

```bash
python -c "from src.data_ingestion.generate_sample_data import generate_retail_demand; generate_retail_demand()"
```

This generates the daily synthetic retail dataset.

### 6. Run the dashboard

```bash
streamlit run dashboard/app.py
```

Open the local URL displayed in your terminal, usually:

```text
http://localhost:8501
```

---

## Running Tests

Run the complete test suite:

```bash
pytest -v
```

Run individual test modules:

```bash
pytest tests/test_data.py -v

pytest tests/test_forecasting.py -v

pytest tests/test_inventory.py -v

pytest tests/test_forecast_inventory.py -v
```

The project currently has **23 passing tests**.

---

## Future Improvements

Potential extensions include:

- Integration with real retail sales datasets.
- PostgreSQL-based data storage and retrieval.
- Additional forecasting models and time-series methods.
- Forecast uncertainty intervals.
- Supplier lead-time variability.
- Purchase order and replenishment tracking.
- Inventory holding and stockout cost optimization.
- Automated model retraining.
- Forecast monitoring and drift detection.
- Cloud deployment.

---

## Disclaimer

DemandIQ is an educational and portfolio demonstration project using synthetic retail demand data.

Forecasts, inventory classifications and purchasing recommendations are estimates based on simplified assumptions. They should not be treated as guaranteed business outcomes or production purchasing instructions.

---

## Author

**Yug Hiranandani**

B.Tech – Computer Science and Finance

GitHub: [Yug2812](https://github.com/Yug2812)

Project: [Business Optimization & Demand Forecasting Platform](https://github.com/Yug2812/Business-Optimization-Demand-Forecasting-Platform)
