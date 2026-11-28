
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path

# ---------------------------------
# PAGE CONFIGURATION
# ---------------------------------
st.set_page_config(
    page_title="E-Commerce Sales Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------------------------
# DARK PROFESSIONAL THEME
# ---------------------------------
st.markdown("""
<style>
    .stApp {
        background-color: #0B1120;
        color: #F1F5F9;
    }

    [data-testid="stSidebar"] {
        background-color: #111C30;
        border-right: 1px solid #263650;
    }

    [data-testid="stHeader"] {
        background-color: #0B1120;
    }

    h1, h2, h3 {
        color: #F8FAFC !important;
    }

    p, label, span {
        color: #CBD5E1;
    }

    [data-testid="stMetric"] {
        background-color: #16243A;
        border: 1px solid #263D5C;
        padding: 18px;
        border-radius: 12px;
    }

    [data-testid="stMetricLabel"] {
        color: #94A3B8 !important;
    }

    [data-testid="stMetricValue"] {
        color: #60A5FA !important;
    }

    div[data-baseweb="select"] > div {
        background-color: #16243A;
    }

    .main-title {
        font-size: 32px;
        font-weight: 700;
        color: #F8FAFC;
    }

    .subtitle {
        color: #94A3B8;
        font-size: 15px;
    }

    .section-title {
        color: #60A5FA;
        font-size: 21px;
        font-weight: 600;
        margin-top: 20px;
    }

    div.stDownloadButton > button {
        background-color: #2563EB;
        color: white;
        border-radius: 8px;
        border: none;
    }

    div.stDownloadButton > button:hover {
        background-color: #1D4ED8;
        color: white;
    }
</style>
""", unsafe_allow_html=True)


# ---------------------------------
# LOAD DATA
# ---------------------------------
@st.cache_data
def load_data():
    file_path = Path(__file__).parent / "data" / "ecommerce_sales_cleaned.csv"

    if not file_path.exists():
        raise FileNotFoundError(
            f"CSV file not found: {file_path}"
        )

    df = pd.read_csv(file_path)

    df["order_date"] = pd.to_datetime(
        df["order_date"], errors="coerce"
    )

    numeric_columns = [
        "revenue",
        "gross_amount",
        "discount_amount",
        "quantity",
        "unit_price",
        "discount"
    ]

    for col in numeric_columns:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    return df


try:
    df = load_data()
except Exception as e:
    st.error(f"Unable to load dataset: {e}")
    st.stop()


# ---------------------------------
# CHECK REQUIRED COLUMNS
# ---------------------------------
required_columns = [
    "order_id",
    "order_date",
    "customer_id",
    "product_name",
    "category",
    "quantity",
    "revenue",
    "region",
    "payment_method"
]

missing_columns = [
    col for col in required_columns if col not in df.columns
]

if missing_columns:
    st.error(f"Missing columns in dataset: {missing_columns}")
    st.stop()


# ---------------------------------
# SIDEBAR
# ---------------------------------
st.sidebar.markdown("# 📊 E-COMMERCE")
st.sidebar.markdown("### SALES ANALYTICS")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Dashboard",
        "Sales Analysis",
        "Product Analysis",
        "Customer Analysis",
        "Data Explorer"
    ]
)

st.sidebar.markdown("---")
st.sidebar.markdown("### FILTERS")

categories = sorted(df["category"].dropna().unique())

selected_categories = st.sidebar.multiselect(
    "Select Category",
    categories,
    default=categories
)

min_date = df["order_date"].min()
max_date = df["order_date"].max()

if pd.isna(min_date) or pd.isna(max_date):
    st.error("The dataset does not contain valid order dates.")
    st.stop()

date_range = st.sidebar.date_input(
    "Select Date Range",
    value=(min_date.date(), max_date.date()),
    min_value=min_date.date(),
    max_value=max_date.date()
)

# ---------------------------------
# APPLY FILTERS
# ---------------------------------
filtered = df.copy()

filtered = filtered[
    filtered["category"].isin(selected_categories)
]

if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
    start_date, end_date = date_range

    filtered = filtered[
        (filtered["order_date"].dt.date >= start_date) &
        (filtered["order_date"].dt.date <= end_date)
    ]

st.sidebar.markdown("---")
st.sidebar.caption("E-Commerce Analytics Dashboard")


# ---------------------------------
# COMMON FUNCTIONS
# ---------------------------------
def money(value):
    return f"₹{value:,.2f}"


def style_chart(fig):
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0B1120",
        plot_bgcolor="#111C30",
        font=dict(color="#CBD5E1"),
        margin=dict(l=20, r=20, t=45, b=20),
        legend=dict(
            bgcolor="rgba(0,0,0,0)"
        )
    )
    return fig


def show_header(title, description):
    st.markdown(
        f'<div class="main-title">{title}</div>',
        unsafe_allow_html=True
    )
    st.markdown(
        f'<div class="subtitle">{description}</div>',
        unsafe_allow_html=True
    )
    st.markdown("")


def show_kpis(data):
    revenue = data["revenue"].sum()
    orders = data["order_id"].nunique()
    customers = data["customer_id"].nunique()
    units = data["quantity"].sum()

    aov = revenue / orders if orders else 0

    discount = (
        data["discount_amount"].sum()
        if "discount_amount" in data.columns else 0
    )

    col1, col2, col3 = st.columns(3)
    col4, col5, col6 = st.columns(3)

    col1.metric("💰 Total Revenue", money(revenue))
    col2.metric("🛒 Total Orders", f"{orders:,}")
    col3.metric("👥 Total Customers", f"{customers:,}")
    col4.metric("📦 Units Sold", f"{units:,.0f}")
    col5.metric("📈 Average Order Value", money(aov))
    col6.metric("🏷️ Total Discounts", money(discount))


# ---------------------------------
# DASHBOARD PAGE
# ---------------------------------
if page == "Dashboard":

    show_header(
        "📊 Sales Dashboard",
        "Overview of your e-commerce business performance"
    )

    if filtered.empty:
        st.warning("No data available for the selected filters.")
        st.stop()

    show_kpis(filtered)

    st.markdown('<div class="section-title">Sales Performance</div>',
                unsafe_allow_html=True)

    monthly = (
        filtered.dropna(subset=["order_date"])
        .assign(month=lambda x: x["order_date"].dt.to_period("M").astype(str))
        .groupby("month", as_index=False)["revenue"].sum()
    )

    col1, col2 = st.columns(2)

    with col1:
        fig = px.line(
            monthly,
            x="month",
            y="revenue",
            markers=True,
            title="Monthly Revenue Trend"
        )
        fig.update_traces(
            line=dict(color="#3B82F6", width=3),
            marker=dict(size=8)
        )
        fig.update_yaxes(title="Revenue (₹)")
        st.plotly_chart(style_chart(fig), use_container_width=True)

    with col2:
        category_sales = (
            filtered.groupby("category", as_index=False)["revenue"]
            .sum()
            .sort_values("revenue", ascending=False)
        )

        fig = px.pie(
            category_sales,
            names="category",
            values="revenue",
            hole=0.5,
            title="Revenue by Category"
        )
        st.plotly_chart(style_chart(fig), use_container_width=True)

    st.markdown('<div class="section-title">Business Highlights</div>',
                unsafe_allow_html=True)

    best_category = (
        filtered.groupby("category")["revenue"].sum().idxmax()
        if not filtered.empty else "N/A"
    )

    best_region = (
        filtered.groupby("region")["revenue"].sum().idxmax()
        if not filtered.empty else "N/A"
    )

    col1, col2 = st.columns(2)
    col1.info(f"🏆 Top Revenue Category: **{best_category}**")
    col2.info(f"🌍 Top Revenue Region: **{best_region}**")


# ---------------------------------
# SALES ANALYSIS PAGE
# ---------------------------------
elif page == "Sales Analysis":

    show_header(
        "📈 Sales Analysis",
        "Understand revenue patterns and sales distribution"
    )

    if filtered.empty:
        st.warning("No data available for the selected filters.")
        st.stop()

    monthly = (
        filtered.dropna(subset=["order_date"])
        .assign(month=lambda x: x["order_date"].dt.to_period("M").astype(str))
        .groupby("month", as_index=False)["revenue"].sum()
    )

    fig = px.bar(
        monthly,
        x="month",
        y="revenue",
        title="Monthly Sales Revenue",
        text_auto=".2s"
    )
    st.plotly_chart(style_chart(fig), use_container_width=True)

    col1, col2 = st.columns(2)

    with col1:
        region_sales = (
            filtered.groupby("region", as_index=False)["revenue"]
            .sum()
            .sort_values("revenue", ascending=False)
        )

        fig = px.bar(
            region_sales,
            x="region",
            y="revenue",
            title="Revenue by Region",
            color="revenue"
        )
        st.plotly_chart(style_chart(fig), use_container_width=True)

    with col2:
        payment_sales = (
            filtered.groupby("payment_method", as_index=False)["revenue"]
            .sum()
        )

        fig = px.pie(
            payment_sales,
            names="payment_method",
            values="revenue",
            hole=0.4,
            title="Payment Method Distribution"
        )
        st.plotly_chart(style_chart(fig), use_container_width=True)


# ---------------------------------
# PRODUCT ANALYSIS PAGE
# ---------------------------------
elif page == "Product Analysis":

    show_header(
        "📦 Product Analysis",
        "Discover your best-performing products"
    )

    if filtered.empty:
        st.warning("No data available for the selected filters.")
        st.stop()

    product_sales = (
        filtered.groupby("product_name", as_index=False)
        .agg(
            revenue=("revenue", "sum"),
            quantity=("quantity", "sum")
        )
    )

    top_products = product_sales.nlargest(10, "revenue")

    col1, col2 = st.columns(2)

    with col1:
        fig = px.bar(
            top_products.sort_values("revenue"),
            x="revenue",
            y="product_name",
            orientation="h",
            title="Top 10 Products by Revenue",
            color="revenue"
        )
        st.plotly_chart(style_chart(fig), use_container_width=True)

    with col2:
        top_quantity = product_sales.nlargest(10, "quantity")

        fig = px.bar(
            top_quantity.sort_values("quantity"),
            x="quantity",
            y="product_name",
            orientation="h",
            title="Top 10 Products by Quantity",
            color="quantity"
        )
        st.plotly_chart(style_chart(fig), use_container_width=True)

    st.markdown("### Product Performance Table")
    st.dataframe(
        product_sales.sort_values("revenue", ascending=False),
        use_container_width=True,
        hide_index=True
    )


# ---------------------------------
# CUSTOMER ANALYSIS PAGE
# ---------------------------------
elif page == "Customer Analysis":

    show_header(
        "👥 Customer Analysis",
        "Explore customer purchasing behaviour"
    )

    if filtered.empty:
        st.warning("No data available for the selected filters.")
        st.stop()

    customer_sales = (
        filtered.groupby("customer_id", as_index=False)
        .agg(
            revenue=("revenue", "sum"),
            orders=("order_id", "nunique")
        )
        .sort_values("revenue", ascending=False)
    )

    col1, col2 = st.columns(2)

    with col1:
        fig = px.bar(
            customer_sales.head(10).sort_values("revenue"),
            x="revenue",
            y="customer_id",
            orientation="h",
            title="Top 10 Customers by Revenue"
        )
        st.plotly_chart(style_chart(fig), use_container_width=True)

    with col2:
        if "is_weekend" in filtered.columns:
            weekend_data = filtered.copy()

            weekend_data["Day Type"] = (
                weekend_data["is_weekend"]
                .astype(str)
                .str.lower()
                .map({
                    "true": "Weekend",
                    "1": "Weekend",
                    "1.0": "Weekend",
                    "false": "Weekday",
                    "0": "Weekday",
                    "0.0": "Weekday"
                })
                .fillna("Unknown")
            )

            weekend_sales = (
                weekend_data.groupby("Day Type", as_index=False)["revenue"]
                .sum()
            )

            fig = px.pie(
                weekend_sales,
                names="Day Type",
                values="revenue",
                title="Weekend vs Weekday Revenue",
                hole=0.4
            )
            st.plotly_chart(style_chart(fig), use_container_width=True)
        else:
            st.info("Weekend information is not available.")

    st.markdown("### Customer Performance")
    st.dataframe(
        customer_sales,
        use_container_width=True,
        hide_index=True
    )


# ---------------------------------
# DATA EXPLORER PAGE
# ---------------------------------
elif page == "Data Explorer":

    show_header(
        "🔍 Data Explorer",
        "Explore, inspect and download your sales dataset"
    )

    st.markdown("### Dataset Overview")

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Rows", f"{len(filtered):,}")
    col2.metric("Total Columns", f"{len(filtered.columns):,}")
    col3.metric(
        "Missing Values",
        f"{filtered.isna().sum().sum():,}"
    )

    st.markdown("### Filtered Dataset")

    st.dataframe(
        filtered,
        use_container_width=True,
        hide_index=True
    )

    csv = filtered.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="⬇️ Download Filtered CSV",
        data=csv,
        file_name="ecommerce_sales_filtered.csv",
        mime="text/csv"
    )

    st.markdown("### Missing Values by Column")

    missing = (
        filtered.isna().sum()
        .reset_index()
    )
    missing.columns = ["Column", "Missing Values"]

    st.dataframe(
        missing,
        use_container_width=True,
        hide_index=True
    )


# ---------------------------------
# FOOTER
# ---------------------------------
st.markdown("---")
st.markdown(
    "<center style='color:#64748B;'>"
    "E-Commerce Sales Analytics Dashboard | Built with Python & Streamlit"
    "</center>",
    unsafe_allow_html=True
)
