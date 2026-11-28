"""Generate a realistic raw e-commerce sales dataset with intentional data quality issues
for demonstrating Pandas and NumPy data cleaning and preprocessing.
"""

from pathlib import Path
import numpy as np
import pandas as pd


def generate_raw_dataset(output_path: Path, n_rows: int = 1200, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    products = [
        ("Wireless Noise-Canceling Headphones", "Electronics", 149.99),
        ("Smart Fitness Watch", "Electronics", 199.99),
        ("4K USB-C Monitor", "Electronics", 349.00),
        ("Mechanical Keyboard", "Electronics", 89.50),
        ("Ergonomic Office Chair", "Home & Office", 259.00),
        ("LED Desk Lamp", "Home & Office", 39.99),
        ("Standing Desk Mat", "Home & Office", 49.50),
        ("Stainless Steel Coffee Maker", "Kitchen", 119.00),
        ("Air Fryer 5L", "Kitchen", 109.99),
        ("Insulated Water Bottle", "Sports & Outdoors", 28.00),
        ("Yoga Mat Pro", "Sports & Outdoors", 45.00),
        ("Running Shoes", "Apparel", 95.00),
        ("Cotton Hoodie", "Apparel", 55.00),
        ("Travel Backpack", "Accessories", 74.99),
    ]

    regions = ["North America", "Europe", "Asia Pacific", "Latin America"]
    region_weights = [0.42, 0.28, 0.20, 0.10]
    payment_methods = ["Credit Card", "PayPal", "Debit Card", "UPI / Digital Wallet"]

    # Create seasonal monthly weights (Q4 holiday surge in Nov/Dec, dip in Feb)
    date_range = pd.date_range("2025-01-01", "2025-12-31", freq="D")
    month_weights = np.array([0.85, 0.78, 0.90, 0.95, 1.00, 1.05, 1.02, 1.08, 1.12, 1.18, 1.45, 1.62])
    day_probs = np.array([month_weights[d.month - 1] for d in date_range], dtype=float)
    # Slight weekend boost
    day_probs *= np.where(date_range.day_of_week >= 5, 1.15, 1.0)
    day_probs /= day_probs.sum()

    chosen_dates = rng.choice(date_range, size=n_rows, p=day_probs)
    product_indices = rng.choice(
        len(products),
        size=n_rows,
        p=[0.11, 0.10, 0.06, 0.08, 0.06, 0.07, 0.05, 0.07, 0.08, 0.08, 0.06, 0.07, 0.06, 0.05],
    )

    rows = []
    for idx in range(n_rows):
        prod_name, category, base_price = products[product_indices[idx]]
        order_date = pd.Timestamp(chosen_dates[idx])
        quantity = int(rng.choice([1, 2, 3, 4, 5], p=[0.55, 0.25, 0.12, 0.05, 0.03]))
        discount = float(rng.choice([0.0, 0.05, 0.10, 0.15, 0.20], p=[0.45, 0.20, 0.18, 0.10, 0.07]))
        region = str(rng.choice(regions, p=region_weights))
        payment = str(rng.choice(payment_methods, p=[0.48, 0.24, 0.16, 0.12]))
        customer_id = f"CUST-{int(rng.integers(1001, 1450))}"

        # Introduce slight realistic price variations
        unit_price = round(base_price * float(rng.uniform(0.96, 1.04)), 2)

        rows.append(
            {
                "order_id": f"ORD-{10000 + idx}",
                "order_date": order_date.strftime("%Y-%m-%d"),
                "customer_id": customer_id,
                "product_name": prod_name,
                "category": category,
                "quantity": quantity,
                "unit_price": unit_price,
                "discount": discount,
                "region": region,
                "payment_method": payment,
            }
        )

    df = pd.DataFrame(rows)

    # Inject realistic data quality issues for cleaning demonstration
    # 1. Missing values
    missing_qty_idx = rng.choice(df.index, size=18, replace=False)
    missing_price_idx = rng.choice(df.index, size=14, replace=False)
    missing_cust_idx = rng.choice(df.index, size=22, replace=False)
    df.loc[missing_qty_idx, "quantity"] = np.nan
    df.loc[missing_price_idx, "unit_price"] = np.nan
    df.loc[missing_cust_idx, "customer_id"] = None

    # 2. Invalid / negative quantities and zero prices
    bad_qty_idx = rng.choice(df.index, size=8, replace=False)
    df.loc[bad_qty_idx[:5], "quantity"] = -1
    df.loc[bad_qty_idx[5:], "quantity"] = 0

    # 3. Inconsistent casing and extra whitespace in categorical fields
    messy_cat_idx = rng.choice(df.index, size=35, replace=False)
    df.loc[messy_cat_idx[:15], "category"] = df.loc[messy_cat_idx[:15], "category"].str.lower() + " "
    df.loc[messy_cat_idx[15:], "region"] = " " + df.loc[messy_cat_idx[15:], "region"].str.upper()

    # 4. Mixed date format strings
    slash_date_idx = rng.choice(df.index, size=30, replace=False)
    df.loc[slash_date_idx, "order_date"] = pd.to_datetime(df.loc[slash_date_idx, "order_date"]).dt.strftime("%m/%d/%Y")

    # 5. Exact duplicate rows
    duplicates = df.sample(n=25, random_state=seed)
    df = pd.concat([df, duplicates], ignore_index=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return df


if __name__ == "__main__":
    raw_path = Path(__file__).resolve().parent / "ecommerce_sales_raw.csv"
    dataset = generate_raw_dataset(raw_path)
    print(f"Generated raw dataset at {raw_path} with {len(dataset)} rows and {dataset.shape[1]} columns.")
