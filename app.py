import streamlit as st
import pandas as pd
import plotly.express as px
import random
import math

# --------------------------------
# PAGE CONFIGURATION
# --------------------------------

st.set_page_config(
    page_title="Customer Segmentation Dashboard",
    page_icon="📊",
    layout="wide"
)

# --------------------------------
# TITLE
# --------------------------------

st.title("📊 Customer Segmentation Dashboard")

st.markdown(
    "### Customer Behaviour Analysis using Python and Machine Learning"
)

st.markdown("---")

# --------------------------------
# LOAD DATASET
# --------------------------------

@st.cache_data
def load_data():
    return pd.read_csv("customer_data.csv")

try:
    df = load_data()

    required_columns = [
        "CustomerID",
        "Gender",
        "Age",
        "AnnualIncome",
        "SpendingScore",
        "PurchaseFrequency",
        "TotalPurchases"
    ]

    if not all(col in df.columns for col in required_columns):
        st.error("Dataset columns are missing or incorrect.")
        st.stop()

    df = df[required_columns].copy()

    numeric_columns = [
        "CustomerID",
        "Age",
        "AnnualIncome",
        "SpendingScore",
        "PurchaseFrequency",
        "TotalPurchases"
    ]

    for col in numeric_columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna().reset_index(drop=True)

    if len(df) < 4:
        st.error("At least 4 valid customer records are required.")
        st.stop()

except Exception as e:
    st.error(f"Error loading dataset: {e}")
    st.stop()


# --------------------------------
# SIDEBAR FILTERS
# --------------------------------

st.sidebar.title("🎛️ Dashboard Filters")

gender_options = sorted(df["Gender"].unique())

selected_gender = st.sidebar.multiselect(
    "Select Gender",
    gender_options,
    default=gender_options
)

age_range = st.sidebar.slider(
    "Select Age Range",
    int(df["Age"].min()),
    int(df["Age"].max()),
    (int(df["Age"].min()), int(df["Age"].max()))
)

filtered_df = df[
    (df["Gender"].isin(selected_gender)) &
    (df["Age"].between(age_range[0], age_range[1]))
].copy()


# --------------------------------
# K-MEANS CLUSTERING
# WITHOUT SCIKIT-LEARN
# --------------------------------

features = [
    "Age",
    "AnnualIncome",
    "SpendingScore",
    "PurchaseFrequency",
    "TotalPurchases"
]

# Standardization
data = df[features].astype(float)

means = data.mean()
stds = data.std().replace(0, 1)

scaled_data = (
    (data - means) / stds
).values.tolist()

# Initialize clusters
k = 4
rng = random.Random(42)

initial_indices = rng.sample(range(len(scaled_data)), k)

centers = [
    scaled_data[i][:]
    for i in initial_indices
]

# K-Means algorithm
for iteration in range(100):

    clusters = [[] for _ in range(k)]

    # Assign customers to nearest cluster
    for point in scaled_data:

        distances = [
            sum(
                (point[j] - center[j]) ** 2
                for j in range(len(features))
            )
            for center in centers
        ]

        cluster_id = distances.index(min(distances))

        clusters[cluster_id].append(point)

    # Update cluster centers
    new_centers = []

    for i in range(k):

        if clusters[i]:

            center = [
                sum(point[j] for point in clusters[i])
                / len(clusters[i])
                for j in range(len(features))
            ]

            new_centers.append(center)

        else:
            new_centers.append(centers[i])

    # Check convergence
    if all(
        sum(
            (new_centers[i][j] - centers[i][j]) ** 2
            for j in range(len(features))
        ) < 0.000001
        for i in range(k)
    ):

        centers = new_centers
        break

    centers = new_centers

# Assign final cluster labels
labels = []

for point in scaled_data:

    distances = [
        sum(
            (point[j] - center[j]) ** 2
            for j in range(len(features))
        )
        for center in centers
    ]

    labels.append(distances.index(min(distances)))

df["Cluster"] = labels

filtered_df = df[
    (df["Gender"].isin(selected_gender)) &
    (df["Age"].between(age_range[0], age_range[1]))
].copy()


# --------------------------------
# BUSINESS OVERVIEW
# --------------------------------

st.subheader("📌 Business Overview")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        "Total Customers",
        len(filtered_df)
    )

with col2:
    st.metric(
        "Average Age",
        round(filtered_df["Age"].mean(), 1)
        if not filtered_df.empty else 0
    )

with col3:
    st.metric(
        "Average Income",
        f"₹{filtered_df['AnnualIncome'].mean():,.0f}"
        if not filtered_df.empty else "₹0"
    )

with col4:
    st.metric(
        "Average Spending Score",
        round(filtered_df["SpendingScore"].mean(), 1)
        if not filtered_df.empty else 0
    )


st.markdown("---")


# --------------------------------
# CUSTOMER ANALYSIS
# --------------------------------

st.subheader("📈 Customer Analysis")

if not filtered_df.empty:

    col1, col2 = st.columns(2)

    # Gender Distribution
    with col1:

        fig = px.pie(
            filtered_df,
            names="Gender",
            title="Gender Distribution",
            hole=0.4
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    # Income Distribution
    with col2:

        fig = px.histogram(
            filtered_df,
            x="AnnualIncome",
            color="Gender",
            title="Annual Income Distribution",
            nbins=10
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    col3, col4 = st.columns(2)

    # Spending Score
    with col3:

        fig = px.histogram(
            filtered_df,
            x="SpendingScore",
            color="Gender",
            title="Spending Score Distribution",
            nbins=10
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    # Income vs Spending
    with col4:

        fig = px.scatter(
            filtered_df,
            x="AnnualIncome",
            y="SpendingScore",
            color="Cluster",
            size="TotalPurchases",
            hover_data=["CustomerID", "Gender"],
            title="Customer Segmentation"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )


st.markdown("---")


# --------------------------------
# CUSTOMER SEGMENTATION
# --------------------------------

st.subheader("🎯 Customer Segments")

cluster_summary = filtered_df.groupby("Cluster").agg({

    "CustomerID": "count",

    "AnnualIncome": "mean",

    "SpendingScore": "mean",

    "PurchaseFrequency": "mean",

    "TotalPurchases": "mean"

}).round(2)

cluster_summary = cluster_summary.rename(
    columns={
        "CustomerID": "Customer Count",
        "AnnualIncome": "Average Income",
        "SpendingScore": "Average Spending",
        "PurchaseFrequency": "Average Frequency",
        "TotalPurchases": "Average Purchases"
    }
)

st.dataframe(
    cluster_summary,
    use_container_width=True
)


# --------------------------------
# CUSTOMER DETAILS
# --------------------------------

st.markdown("---")

st.subheader("👥 Customer Details")

st.dataframe(
    filtered_df,
    use_container_width=True
)


# --------------------------------
# DOWNLOAD REPORT
# --------------------------------

st.subheader("📥 Download Customer Report")

csv_data = filtered_df.to_csv(index=False).encode("utf-8")

st.download_button(
    label="Download Customer Report",
    data=csv_data,
    file_name="customer_segmentation_report.csv",
    mime="text/csv"
)


# --------------------------------
# FOOTER
# --------------------------------

st.markdown("---")

st.success(
    "✅ Customer Segmentation Dashboard Loaded Successfully!"
)

st.markdown(
    "**Developed using Python, Pandas, Plotly and K-Means Clustering**"
)

st.caption("Customer Segmentation Project | 2026")