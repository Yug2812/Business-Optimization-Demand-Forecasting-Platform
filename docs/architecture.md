
# System Architecture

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
