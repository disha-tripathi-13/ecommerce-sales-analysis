# E-Commerce Sales Analysis | Python Data Analysis Project

A clean, end-to-end Python data analysis project demonstrating data cleaning, preprocessing, exploratory analysis, and business visualization using **Python**, **Pandas**, **NumPy**, and **Matplotlib**.

## Project Overview
- **Data Cleaning & Preprocessing (`Pandas`, `NumPy`):** Removes duplicate orders, standardizes inconsistent text casing/whitespace, parses mixed date formats, labels missing customer IDs as `CUST-GUEST`, imputes missing/invalid quantities by category median and missing unit prices by product median, and engineers revenue/time/tier features.
- **Sales & Trend Analysis:** Computes core KPIs (total net revenue, order volume, units sold, average and median order value), monthly revenue trends, top-selling products, category and regional performance, weekday vs. weekend demand, and discount-tier behavior.
- **Visualizations (`Matplotlib`):** Exports 4 charts in `outputs/charts/` and a summary report in `outputs/insights_summary.md`.

## Project Structure
```text
ecommerce-sales-analysis/
├── data/
│   ├── generate_dataset.py          # Generates raw dataset with realistic data-quality issues
│   ├── ecommerce_sales_raw.csv      # Raw order records (1,225 rows)
│   └── ecommerce_sales_cleaned.csv  # Cleaned dataset (1,200 rows)
├── outputs/
│   ├── charts/
│   │   ├── 01_monthly_revenue_trend.png
│   │   ├── 02_top_selling_products.png
│   │   ├── 03_revenue_by_category_region.png
│   │   └── 04_sales_patterns_weekday_discount.png
│   └── insights_summary.md
├── src/
│   └── analysis.py                  # Main cleaning, analysis, and visualization pipeline
├── requirements.txt
└── README.md
```

## Setup & Usage
```bash
# 1. Create and activate a virtual environment
python -m venv .venv
.venv\Scripts\activate   # Windows

# 2. Install dependencies
pip install -r requirements.txt

# 3. (Optional) Regenerate the raw dataset
python data/generate_dataset.py

# 4. Run the full analysis pipeline
python src/analysis.py
```

## Key Results (Sample 2025 Dataset)
- **Total Net Revenue:** $247,807.71 across **1,200** cleaned orders (**2,143** units sold)
- **Average Order Value (AOV):** $206.51 (Median: $139.97)
- **Peak Month:** December ($33,325.89), with Q4 (Oct–Dec) contributing **32.8%** of annual revenue
- **Top Category:** Electronics ($134,643.04, **54.3%** share), led by **4K USB-C Monitor** ($45,420.70)
- **Top Region:** North America ($110,827.78, **44.7%** share)
- **Weekend Lift:** Average daily weekend revenue ($37,654.85/day) exceeded weekdays ($34,499.60/day) by **+9.1%**
