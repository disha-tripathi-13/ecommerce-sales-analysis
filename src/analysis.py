"""E-Commerce Sales Analysis using Python, Pandas, NumPy, and Matplotlib.

Pipeline:
1. Load raw e-commerce sales data (or generate sample raw data if missing).
2. Clean and preprocess records with Pandas and NumPy.
3. Analyze revenue trends, top-selling products, category/region breakdown, and sales patterns.
4. Export Matplotlib visualizations and a concise business insights report.
"""

import os
from pathlib import Path
import sys
import tempfile

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "mplconfig"))

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.generate_dataset import generate_raw_dataset


RAW_DATA_PATH = PROJECT_ROOT / "data" / "ecommerce_sales_raw.csv"
CLEAN_DATA_PATH = PROJECT_ROOT / "data" / "ecommerce_sales_cleaned.csv"
CHARTS_DIR = PROJECT_ROOT / "outputs" / "charts"
INSIGHTS_PATH = PROJECT_ROOT / "outputs" / "insights_summary.md"

PALETTE = {
    "primary": "#1f4e78",
    "secondary": "#2e86ab",
    "accent": "#e07a5f",
    "highlight": "#3d9970",
    "muted": "#8d99ae",
    "grid": "#e5e7eb",
}


def load_raw_data(path: Path) -> pd.DataFrame:
    """Load raw CSV data, generating the sample dataset first if it does not exist."""
    if not path.exists():
        generate_raw_dataset(path)
    return pd.read_csv(path)


def clean_and_preprocess(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Clean raw sales records and engineer analysis features using Pandas and NumPy."""
    stats: dict[str, int] = {"raw_rows": len(df)}

    cleaned = df.copy()

    # 1. Remove exact duplicate orders
    before_dedup = len(cleaned)
    cleaned = cleaned.drop_duplicates()
    stats["duplicates_removed"] = before_dedup - len(cleaned)

    # 2. Standardize string columns (trim whitespace and normalize casing)
    for col in ["product_name", "category", "region", "payment_method"]:
        cleaned[col] = cleaned[col].astype(str).str.strip()

    cleaned["category"] = cleaned["category"].str.title()
    cleaned["region"] = cleaned["region"].str.title()
    cleaned["payment_method"] = cleaned["payment_method"].str.replace("Upi", "UPI", case=False)

    # 3. Parse mixed date formats safely
    cleaned["order_date"] = pd.to_datetime(cleaned["order_date"], format="mixed", errors="coerce")
    invalid_dates = int(cleaned["order_date"].isna().sum())
    cleaned = cleaned.dropna(subset=["order_date"])
    stats["invalid_dates_removed"] = invalid_dates

    # 4. Handle missing customer IDs with an explicit placeholder so revenue is preserved
    missing_customers = int(cleaned["customer_id"].isna().sum())
    cleaned["customer_id"] = cleaned["customer_id"].fillna("CUST-GUEST")
    stats["guest_customers_filled"] = missing_customers

    # 5. Clean numeric columns: replace invalid <= 0 quantities with NaN, then impute or drop
    cleaned["quantity"] = pd.to_numeric(cleaned["quantity"], errors="coerce")
    cleaned["unit_price"] = pd.to_numeric(cleaned["unit_price"], errors="coerce")
    cleaned["discount"] = pd.to_numeric(cleaned["discount"], errors="coerce").fillna(0.0)

    invalid_qty_mask = cleaned["quantity"].isna() | (cleaned["quantity"] <= 0)
    stats["invalid_or_missing_qty_fixed"] = int(invalid_qty_mask.sum())
    # Impute missing/invalid quantity using median quantity per category via NumPy/Pandas
    category_medians = cleaned.loc[~invalid_qty_mask].groupby("category")["quantity"].median()
    global_median_qty = float(cleaned.loc[~invalid_qty_mask, "quantity"].median())
    imputed_qty = cleaned.loc[invalid_qty_mask, "category"].map(category_medians).fillna(global_median_qty)
    cleaned.loc[invalid_qty_mask, "quantity"] = np.round(imputed_qty.to_numpy())
    cleaned["quantity"] = cleaned["quantity"].astype(int)

    # Impute missing unit_price using each product's median observed unit_price
    missing_price_mask = cleaned["unit_price"].isna() | (cleaned["unit_price"] <= 0)
    stats["missing_unit_price_imputed"] = int(missing_price_mask.sum())
    product_median_price = cleaned.groupby("product_name")["unit_price"].transform("median")
    cleaned.loc[missing_price_mask, "unit_price"] = product_median_price[missing_price_mask]
    cleaned = cleaned.dropna(subset=["unit_price"])

    # 6. Feature engineering with NumPy & Pandas
    cleaned["gross_amount"] = np.round(cleaned["quantity"] * cleaned["unit_price"], 2)
    cleaned["discount_amount"] = np.round(cleaned["gross_amount"] * cleaned["discount"], 2)
    cleaned["revenue"] = np.round(cleaned["gross_amount"] - cleaned["discount_amount"], 2)

    cleaned["order_month"] = cleaned["order_date"].dt.to_period("M").astype(str)
    cleaned["month_name"] = cleaned["order_date"].dt.strftime("%b")
    cleaned["month_num"] = cleaned["order_date"].dt.month
    cleaned["quarter"] = "Q" + cleaned["order_date"].dt.quarter.astype(str)
    cleaned["day_of_week"] = cleaned["order_date"].dt.day_name()
    cleaned["is_weekend"] = np.where(cleaned["order_date"].dt.day_of_week >= 5, "Weekend", "Weekday")

    cleaned["order_tier"] = np.select(
        [cleaned["revenue"] < 100, cleaned["revenue"] < 300, cleaned["revenue"] >= 300],
        ["Low (<$100)", "Medium ($100-$299)", "High ($300+)"],
        default="Medium ($100-$299)",
    )

    cleaned = cleaned.sort_values("order_date").reset_index(drop=True)
    stats["cleaned_rows"] = len(cleaned)
    return cleaned, stats


def compute_metrics(df: pd.DataFrame) -> dict:
    """Compute core KPIs, monthly trends, product rankings, and pattern breakdowns."""
    total_revenue = float(df["revenue"].sum())
    total_orders = int(df["order_id"].nunique())
    total_units = int(df["quantity"].sum())
    avg_order_value = float(np.mean(df["revenue"]))
    median_order_value = float(np.median(df["revenue"]))

    monthly = (
        df.groupby(["month_num", "order_month", "month_name"], as_index=False)
        .agg(
            revenue=("revenue", "sum"),
            orders=("order_id", "count"),
            units=("quantity", "sum"),
            avg_order_value=("revenue", "mean"),
        )
        .sort_values("month_num")
    )
    monthly["mom_growth_pct"] = monthly["revenue"].pct_change() * 100

    top_products = (
        df.groupby(["product_name", "category"], as_index=False)
        .agg(
            revenue=("revenue", "sum"),
            units_sold=("quantity", "sum"),
            orders=("order_id", "count"),
            avg_price=("unit_price", "mean"),
        )
        .sort_values("revenue", ascending=False)
    )

    by_category = (
        df.groupby("category", as_index=False)
        .agg(revenue=("revenue", "sum"), orders=("order_id", "count"), units=("quantity", "sum"))
        .sort_values("revenue", ascending=False)
    )
    by_category["revenue_share_pct"] = (by_category["revenue"] / total_revenue) * 100

    by_region = (
        df.groupby("region", as_index=False)
        .agg(revenue=("revenue", "sum"), orders=("order_id", "count"), avg_order=("revenue", "mean"))
        .sort_values("revenue", ascending=False)
    )
    by_region["revenue_share_pct"] = (by_region["revenue"] / total_revenue) * 100

    weekday_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    by_weekday = (
        df.groupby("day_of_week", as_index=False)
        .agg(revenue=("revenue", "sum"), orders=("order_id", "count"), avg_order=("revenue", "mean"))
    )
    by_weekday["day_of_week"] = pd.Categorical(by_weekday["day_of_week"], categories=weekday_order, ordered=True)
    by_weekday = by_weekday.sort_values("day_of_week")

    by_discount = (
        df.groupby("discount", as_index=False)
        .agg(
            orders=("order_id", "count"),
            total_revenue=("revenue", "sum"),
            avg_order_value=("revenue", "mean"),
            avg_quantity=("quantity", "mean"),
        )
        .sort_values("discount")
    )
    by_discount["discount_label"] = (by_discount["discount"] * 100).astype(int).astype(str) + "%"

    by_payment = (
        df.groupby("payment_method", as_index=False)
        .agg(orders=("order_id", "count"), revenue=("revenue", "sum"))
        .sort_values("orders", ascending=False)
    )

    return {
        "kpis": {
            "total_revenue": total_revenue,
            "total_orders": total_orders,
            "total_units": total_units,
            "avg_order_value": avg_order_value,
            "median_order_value": median_order_value,
        },
        "monthly": monthly,
        "top_products": top_products,
        "by_category": by_category,
        "by_region": by_region,
        "by_weekday": by_weekday,
        "by_discount": by_discount,
        "by_payment": by_payment,
    }


def _style_axis(ax: plt.Axes, grid_axis: str = "y") -> None:
    """Apply clean, consistent styling to a Matplotlib Axes."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#cccccc")
    ax.spines["bottom"].set_color("#cccccc")
    ax.grid(axis=grid_axis, linestyle="--", alpha=0.5, color=PALETTE["grid"])
    ax.set_axisbelow(True)


def create_visualizations(metrics: dict, charts_dir: Path) -> list[Path]:
    """Generate and save Matplotlib charts for revenue trends, products, and sales patterns."""
    charts_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold"})

    saved_paths: list[Path] = []

    # 1. Monthly Revenue Trend & Order Volume
    monthly = metrics["monthly"]
    fig, ax1 = plt.subplots(figsize=(10, 5.2))
    ax1.plot(
        monthly["month_name"],
        monthly["revenue"],
        marker="o",
        linewidth=2.5,
        color=PALETTE["primary"],
        label="Monthly Revenue ($)",
    )
    ax1.fill_between(monthly["month_name"], monthly["revenue"], color=PALETTE["secondary"], alpha=0.14)
    mean_rev = float(np.mean(monthly["revenue"]))
    ax1.axhline(mean_rev, color=PALETTE["accent"], linestyle="--", linewidth=1.4, label=f"Monthly Avg (${mean_rev:,.0f})")

    peak_idx = int(monthly["revenue"].idxmax())
    peak_row = monthly.loc[peak_idx]
    ax1.annotate(
        f"Peak: ${peak_row['revenue']:,.0f}",
        xy=(peak_row["month_name"], peak_row["revenue"]),
        xytext=(-45, 14),
        textcoords="offset points",
        fontsize=9,
        fontweight="bold",
        color=PALETTE["primary"],
        arrowprops={"arrowstyle": "->", "color": PALETTE["primary"], "lw": 1},
    )

    ax1.set_ylim(0, float(monthly["revenue"].max()) * 1.16)
    ax1.set_title("Monthly E-Commerce Revenue Trend (2025)", pad=14)
    ax1.set_xlabel("Month")
    ax1.set_ylabel("Revenue (USD)")
    ax1.yaxis.set_major_formatter(mtick.StrMethodFormatter("${x:,.0f}"))
    _style_axis(ax1, grid_axis="y")
    ax1.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    chart1 = charts_dir / "01_monthly_revenue_trend.png"
    fig.savefig(chart1, dpi=150)
    plt.close(fig)
    saved_paths.append(chart1)

    # 2. Top 10 Selling Products by Revenue
    top10 = metrics["top_products"].head(10).sort_values("revenue", ascending=True)
    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    bars = ax.barh(top10["product_name"], top10["revenue"], color=PALETTE["secondary"], height=0.65)
    bars[-1].set_color(PALETTE["primary"])

    max_rev = float(top10["revenue"].max())
    for bar, (_, row) in zip(bars, top10.iterrows()):
        ax.text(
            bar.get_width() + max_rev * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"${row['revenue']:,.0f} ({int(row['units_sold'])} units)",
            va="center",
            fontsize=8.8,
            color="#222222",
        )

    ax.set_xlim(0, max_rev * 1.28)
    ax.set_title("Top 10 Best-Selling Products by Revenue", pad=12)
    ax.set_xlabel("Total Revenue (USD)")
    ax.xaxis.set_major_formatter(mtick.StrMethodFormatter("${x:,.0f}"))
    _style_axis(ax, grid_axis="x")
    fig.tight_layout()
    chart2 = charts_dir / "02_top_selling_products.png"
    fig.savefig(chart2, dpi=150)
    plt.close(fig)
    saved_paths.append(chart2)

    # 3. Revenue by Category and Region
    by_cat = metrics["by_category"].sort_values("revenue", ascending=True)
    by_reg = metrics["by_region"].sort_values("revenue", ascending=True)
    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(12, 5))

    cat_bars = ax_left.barh(by_cat["category"], by_cat["revenue"], color=PALETTE["primary"], height=0.6)
    cat_max = float(by_cat["revenue"].max())
    for bar, (_, row) in zip(cat_bars, by_cat.iterrows()):
        ax_left.text(
            bar.get_width() + cat_max * 0.02,
            bar.get_y() + bar.get_height() / 2,
            f"${row['revenue']:,.0f} ({row['revenue_share_pct']:.1f}%)",
            va="center",
            fontsize=8.5,
        )
    k_formatter = mtick.FuncFormatter(lambda x, _: f"${x / 1000:.0f}k")
    ax_left.set_xlim(0, cat_max * 1.38)
    ax_left.set_title("Revenue by Product Category")
    ax_left.set_xlabel("Revenue (USD)")
    ax_left.xaxis.set_major_locator(mtick.MaxNLocator(5))
    ax_left.xaxis.set_major_formatter(k_formatter)
    _style_axis(ax_left, grid_axis="x")

    reg_bars = ax_right.barh(by_reg["region"], by_reg["revenue"], color=PALETTE["highlight"], height=0.55)
    reg_max = float(by_reg["revenue"].max())
    for bar, (_, row) in zip(reg_bars, by_reg.iterrows()):
        ax_right.text(
            bar.get_width() + reg_max * 0.02,
            bar.get_y() + bar.get_height() / 2,
            f"${row['revenue']:,.0f} ({row['revenue_share_pct']:.1f}%)",
            va="center",
            fontsize=8.5,
        )
    ax_right.set_xlim(0, reg_max * 1.38)
    ax_right.set_title("Revenue by Region")
    ax_right.set_xlabel("Revenue (USD)")
    ax_right.xaxis.set_major_locator(mtick.MaxNLocator(5))
    ax_right.xaxis.set_major_formatter(k_formatter)
    _style_axis(ax_right, grid_axis="x")

    fig.suptitle("Category & Regional Revenue Performance", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    chart3 = charts_dir / "03_revenue_by_category_region.png"
    fig.savefig(chart3, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(chart3)

    # 4. Sales Patterns: Day of Week & Discount Impact
    by_day = metrics["by_weekday"]
    by_disc = metrics["by_discount"]
    fig, (ax_day, ax_disc) = plt.subplots(1, 2, figsize=(12, 4.8))

    day_colors = [
        PALETTE["accent"] if d in ("Saturday", "Sunday") else PALETTE["secondary"]
        for d in by_day["day_of_week"]
    ]
    ax_day.bar(by_day["day_of_week"].astype(str).str[:3], by_day["revenue"], color=day_colors, width=0.6)
    ax_day.set_title("Revenue by Day of Week (Weekends Highlighted)")
    ax_day.set_xlabel("Day")
    ax_day.set_ylabel("Total Revenue (USD)")
    ax_day.yaxis.set_major_formatter(mtick.StrMethodFormatter("${x:,.0f}"))
    _style_axis(ax_day, grid_axis="y")

    ax_disc.bar(by_disc["discount_label"], by_disc["avg_order_value"], color=PALETTE["primary"], width=0.55)
    for idx, row in by_disc.reset_index(drop=True).iterrows():
        ax_disc.text(
            idx,
            row["avg_order_value"] + 4,
            f"${row['avg_order_value']:.0f}\n({int(row['orders'])} ord)",
            ha="center",
            va="bottom",
            fontsize=8.3,
        )
    ax_disc.set_ylim(0, float(by_disc["avg_order_value"].max()) * 1.22)
    ax_disc.set_title("Average Order Value by Discount Tier")
    ax_disc.set_xlabel("Discount Rate")
    ax_disc.set_ylabel("Avg Order Value (USD)")
    ax_disc.yaxis.set_major_formatter(mtick.StrMethodFormatter("${x:,.0f}"))
    _style_axis(ax_disc, grid_axis="y")

    fig.tight_layout()
    chart4 = charts_dir / "04_sales_patterns_weekday_discount.png"
    fig.savefig(chart4, dpi=150)
    plt.close(fig)
    saved_paths.append(chart4)

    return saved_paths


def generate_insights_report(stats: dict[str, int], metrics: dict, output_path: Path) -> str:
    """Write a concise markdown summary of cleaning stats, KPIs, and business insights."""
    kpis = metrics["kpis"]
    monthly = metrics["monthly"]
    top_product = metrics["top_products"].iloc[0]
    top_category = metrics["by_category"].iloc[0]
    top_region = metrics["by_region"].iloc[0]
    peak_month = monthly.loc[monthly["revenue"].idxmax()]
    low_month = monthly.loc[monthly["revenue"].idxmin()]

    q4_rev = float(monthly[monthly["month_num"].isin([10, 11, 12])]["revenue"].sum())
    q4_share = (q4_rev / kpis["total_revenue"]) * 100

    weekend_avg = float(
        metrics["by_weekday"][metrics["by_weekday"]["day_of_week"].isin(["Saturday", "Sunday"])]["revenue"].mean()
    )
    weekday_avg = float(
        metrics["by_weekday"][~metrics["by_weekday"]["day_of_week"].isin(["Saturday", "Sunday"])]["revenue"].mean()
    )
    weekend_lift = ((weekend_avg - weekday_avg) / weekday_avg) * 100

    report = f"""# E-Commerce Sales Analysis — Business Insights Summary

## 1. Data Cleaning & Preprocessing Summary
- **Raw records loaded:** {stats['raw_rows']:,}
- **Exact duplicate rows removed:** {stats['duplicates_removed']:,}
- **Invalid date rows removed:** {stats['invalid_dates_removed']:,}
- **Missing customer IDs labeled as guest (`CUST-GUEST`):** {stats['guest_customers_filled']:,}
- **Missing or invalid (`<= 0`) quantities imputed with category median:** {stats['invalid_or_missing_qty_fixed']:,}
- **Missing unit prices imputed with product median:** {stats['missing_unit_price_imputed']:,}
- **Final cleaned dataset rows:** {stats['cleaned_rows']:,}

## 2. Core Business KPIs
- **Total Net Revenue:** ${kpis['total_revenue']:,.2f}
- **Total Orders Analyzed:** {kpis['total_orders']:,}
- **Total Units Sold:** {kpis['total_units']:,}
- **Average Order Value (AOV):** ${kpis['avg_order_value']:,.2f}
- **Median Order Value:** ${kpis['median_order_value']:,.2f}

## 3. Key Insights & Recommendations
1. **Strong Q4 Seasonal Surge:** {peak_month['month_name']} was the highest-revenue month (**${peak_month['revenue']:,.2f}** across {int(peak_month['orders'])} orders), compared to {low_month['month_name']} (**${low_month['revenue']:,.2f}**). Q4 (Oct–Dec) contributed **{q4_share:.1f}%** of annual revenue—inventory and ad spend should scale ahead of October.
2. **Electronics Drives Category Revenue:** **{top_category['category']}** led all categories with **${top_category['revenue']:,.2f}** (**{top_category['revenue_share_pct']:.1f}%** of total revenue), anchored by **{top_product['product_name']}** (**${top_product['revenue']:,.2f}**, {int(top_product['units_sold'])} units).
3. **Regional Concentration:** **{top_region['region']}** generated the largest share (**{top_region['revenue_share_pct']:.1f}%**, ${top_region['revenue']:,.2f}), showing an opportunity to run targeted growth campaigns in under-indexed regions.
4. **Weekend Demand Pattern:** Average daily revenue on weekends (**${weekend_avg:,.2f}**/day) outperformed weekdays (**${weekday_avg:,.2f}**/day) by **{weekend_lift:+.1f}%**, supporting weekend-focused promotional drops.
"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(report, encoding="utf-8")
    return report


def main() -> None:
    raw_df = load_raw_data(RAW_DATA_PATH)
    cleaned_df, stats = clean_and_preprocess(raw_df)
    cleaned_df.to_csv(CLEAN_DATA_PATH, index=False)

    metrics = compute_metrics(cleaned_df)
    charts = create_visualizations(metrics, CHARTS_DIR)
    report = generate_insights_report(stats, metrics, INSIGHTS_PATH)

    print(report)
    print("Saved cleaned dataset:", CLEAN_DATA_PATH)
    print("Saved insights report:", INSIGHTS_PATH)
    print("Saved charts:")
    for chart in charts:
        print(" -", chart)


if __name__ == "__main__":
    main()
