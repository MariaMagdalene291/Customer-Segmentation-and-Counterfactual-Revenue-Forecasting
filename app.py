import streamlit as st
import pandas as pd
import numpy as np
import pickle

st.set_page_config(page_title="Customer Segmentation System", layout="wide")

st.markdown("""
<style>

/*  MAIN BACKGROUND */
.stApp {
    background: linear-gradient(135deg, #f5f7fa, #e4ecf7);
}

/* SIDEBAR  */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #141e30, #243b55);
    color: white;
}

section[data-testid="stSidebar"] * {
    color: white !important;
}

/*  TITLE  */
h1 {
    text-align: center;
    color: #1f4e79;
    font-weight: 800;
    padding-bottom: 10px;
}

/*  SUBHEADERS  */
h2, h3 {
    color: #1f4e79;
    font-weight: 700;
}

/* METRIC CARDS  */
div[data-testid="metric-container"] {
    background: white;
    border-radius: 18px;
    padding: 18px;
    box-shadow: 0px 6px 18px rgba(0,0,0,0.08);
    transition: 0.3s;
}

div[data-testid="metric-container"]:hover {
    transform: translateY(-5px);
    box-shadow: 0px 8px 22px rgba(0,0,0,0.12);
}

/* BUTTONS */
.stButton > button {
    background: linear-gradient(90deg, #1f4e79, #3c8dbc);
    color: white;
    border-radius: 12px;
    height: 45px;
    font-weight: bold;
    border: none;
    transition: 0.3s;
}

.stButton > button:hover {
    background: linear-gradient(90deg, #163b5c, #2a6d9e);
    transform: scale(1.03);
}

/* ------------------ DATAFRAME ------------------ */
div[data-testid="stDataFrame"] {
    background: white;
    border-radius: 15px;
    padding: 12px;
    box-shadow: 0px 4px 12px rgba(0,0,0,0.08);
}

/* ------------------ INPUT BOXES ------------------ */
input, .stNumberInput input {
    border-radius: 8px !important;
}

/* ------------------ SLIDER ------------------ */
.stSlider > div > div {
    color: #1f4e79 !important;
}

/* ------------------ DIVIDER ------------------ */
hr {
    border: none;
    height: 2px;
    background: linear-gradient(to right, #1f4e79, #3c8dbc);
    margin-top: 25px;
    margin-bottom: 25px;
}

</style>
""", unsafe_allow_html=True)

# Load Saved Models
promo_model = pickle.load(open("promo_model1.pkl", "rb"))
scaler = pickle.load(open("scaler1.pkl", "rb"))
kmeans = pickle.load(open("kmeans.pkl", "rb"))

st.set_page_config(page_title="Customer Segmentation System", layout="wide")

st.title("📊 Customer Segmentation & Historical Promotion Analysis System")

uploaded_file = st.file_uploader("Upload Customer Transaction CSV", type=["csv"])

# RUN ONLY AFTER FILE UPLOAD
if uploaded_file is not None:

    df = pd.read_csv(uploaded_file, encoding="latin1")
    st.success("File uploaded successfully!")

    # DATA CLEANING (MATCH COLAB EXACTLY)
    df['Order Date'] = pd.to_datetime(df['Order Date'])

    # Keep last 12 months
    last_date = df['Order Date'].max()
    df = df[df['Order Date'] >= last_date - pd.DateOffset(months=12)]

    # Create Promotion column
    df['Promotion'] = df['Discount'].apply(lambda x: 1 if x > 0 else 0)

    # Drop duplicates
    df = df.drop_duplicates()

    # Keep valid rows
    df = df[(df['Sales'] > 0) & (df['Quantity'] > 0)]

    # RFM Calculation
    reference_date = df['Order Date'].max()

    rfm = df.groupby('Customer ID').agg({
        'Order Date': lambda x: (reference_date - x.max()).days,
        'Order ID': 'nunique',
        'Sales': 'sum',
        'Discount': 'mean',
        'Profit': 'mean',
        'Category': 'nunique'
    }).reset_index()

    rfm.columns = [
        'Customer ID',
        'Recency',
        'Frequency',
        'Monetary',
        'Avg_Discount',
        'Avg_Profit',
        'Category_Diversity'
    ]

    # Scaling (MUST MATCH TRAINING ORDER)
    feature_cols = [
        'Recency',
        'Frequency',
        'Monetary',
        'Avg_Discount',
        'Avg_Profit',
        'Category_Diversity'
    ]

    X_scaled = scaler.transform(rfm[feature_cols])

    # KMeans Clustering
    rfm['Cluster'] = kmeans.predict(X_scaled)

    # Promotion Prediction
    model_features = feature_cols + ['Cluster']
    rfm['Response_Probability'] = promo_model.predict_proba(rfm[model_features])[:, 1]

    # Threshold Selection
    threshold = st.sidebar.slider(
        "Select Response Probability Threshold",
        0.3, 0.9, 0.6, 0.05
    )

    rfm['Target_Promo'] = rfm['Response_Probability'] > threshold

    # BUSINESS METRICS

    total_customers = len(rfm)
    total_target = rfm['Target_Promo'].sum()
    avg_probability = rfm['Response_Probability'].mean()

    avg_discount = df['Discount'].mean()

    total_sales = rfm['Monetary'].sum()
    mass_promotion_cost = total_sales * avg_discount

    rfm['Targeted_Discount_Cost'] = (
        rfm['Target_Promo'] * rfm['Monetary'] * avg_discount
    )

    targeted_promotion_cost = rfm['Targeted_Discount_Cost'].sum()

    savings = mass_promotion_cost - targeted_promotion_cost
    roi = (savings / targeted_promotion_cost) * 100 if targeted_promotion_cost > 0 else 0

    # HISTORICAL PROMOTION REVENUE

    rev_with_promo = df[df['Promotion'] == 1]['Sales'].sum()
    rev_without_promo = df[df['Promotion'] == 0]['Sales'].sum()
    incremental_revenue = rev_with_promo - rev_without_promo

    # DASHBOARD

    st.subheader("📈 Business Summary")

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Customers", total_customers)
    col2.metric("Customers to Target", total_target)
    col3.metric("Avg Response Probability", f"{avg_probability:.2f}")

    col4, col5 = st.columns(2)
    col4.metric("Mass Promotion Cost", f"₹ {mass_promotion_cost:,.2f}")
    col5.metric("Targeted Promotion Cost", f"₹ {targeted_promotion_cost:,.2f}")

    col6, col7 = st.columns(2)
    col6.metric("Estimated Savings", f"₹ {savings:,.2f}")
    col7.metric("Cost ROI (%)", f"{roi:.2f}%")

    st.subheader("📈 Historical Promotion Revenue Analysis")

    col8, col9 = st.columns(2)
    col8.metric("Revenue With Promotion", f"₹ {rev_with_promo:,.2f}")
    col9.metric("Revenue Without Promotion", f"₹ {rev_without_promo:,.2f}")

    st.metric("Revenue Difference", f"₹ {incremental_revenue:,.2f}")

    # CLUSTER ANALYSIS

    st.subheader("📊 Cluster Distribution")

    cluster_counts = rfm['Cluster'].value_counts().sort_index()

    # Bar chart
    st.bar_chart(cluster_counts)

    # Numeric summary table
    st.subheader("📌 Cluster Counts")

    cluster_df = (
        cluster_counts
        .reset_index()
        .rename(columns={'index': 'Cluster', 'Cluster': 'Customer_Count'})
    )

    cluster_df['Percentage (%)'] = (
        cluster_df['Customer_Count'] /
        cluster_df['Customer_Count'].sum() * 100
    ).round(2)

    st.dataframe(cluster_df)

    # NEW CUSTOMER PREDICTION SECTION

    st.markdown("---")
    st.subheader("🔮 Predict Promotion Response for New Customer")

    st.write("Enter customer RFM details to predict promotion response.")

    col1, col2, col3 = st.columns(3)

    new_recency = col1.number_input("Recency (days)", min_value=0, value=30)
    new_frequency = col2.number_input("Frequency (orders)", min_value=0, value=5)
    new_monetary = col3.number_input("Monetary (total spend)", min_value=0.0, value=5000.0)

    col4, col5, col6 = st.columns(3)

    new_avg_discount = col4.number_input("Avg Discount", min_value=0.0, value=0.1)
    new_avg_profit = col5.number_input("Avg Profit", value=200.0)
    new_category_div = col6.number_input("Category Diversity", min_value=0, value=3)

    if st.button("Predict Promotion Response"):

        # Create dataframe
        new_data = pd.DataFrame([[
            new_recency,
            new_frequency,
            new_monetary,
            new_avg_discount,
            new_avg_profit,
            new_category_div
        ]], columns=feature_cols)

        # Scale
        new_scaled = scaler.transform(new_data)

        # Predict Cluster
        new_cluster = kmeans.predict(new_scaled)[0]

        # Add cluster for model prediction
        new_data['Cluster'] = new_cluster

        # Predict Probability
        new_prob = promo_model.predict_proba(new_data[model_features])[:, 1][0]

        st.success(f"Predicted Cluster: {new_cluster}")
        st.info(f"Promotion Response Probability: {new_prob:.2f}")

        if new_prob > threshold:
            st.success("🎯 This customer SHOULD be targeted for promotion.")
        else:
            st.warning("⚠️ This customer should NOT be targeted.")

    # TOP CUSTOMERS

    st.subheader("🎯 Top Customers to Target")

    st.dataframe(
        rfm[rfm['Target_Promo']]
        .sort_values('Response_Probability', ascending=False)
        [['Customer ID','Recency','Frequency','Monetary','Cluster','Response_Probability']]
        .head(10)
    )