import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from prophet import Prophet
import plotly.express as px
import plotly.graph_objects as go
import joblib

st.set_page_config(
    page_title="UAE Automotive AI Platform",
    page_icon="🚗",
    layout="wide"
)

st.title("🚗 UAE Automotive AI Platform")

st.markdown("---")

tabs = st.tabs([
    "📈 Prophet Forecasting",
    "🤖 XGBoost Sales Prediction",
    "👥 Customer Segmentation",
    "📊 Business Analytics"
])

# =========================================================
# LOAD DATA
# =========================================================

@st.cache_data
def load_data():
    return pd.read_csv(
        "datasets/csv/Master_Training_Dataset.csv"
    )

master_df = load_data()

# =========================================================
# TAB 1 - PROPHET FORECASTING
# =========================================================

with tabs[0]:

    st.header("📈 Prophet Demand Forecasting")

    st.write(
        "Forecast future UAE automotive demand using Prophet."
    )

    prediction_days = st.slider(
        "Select Number of Forecast Days",
        min_value=30,
        max_value=365,
        value=90
    )

    if st.button("Generate Prophet Forecast"):

        forecast_df = master_df.copy()

        forecast_df['Date'] = pd.to_datetime(
            forecast_df['Date']
        )

        daily_sales = forecast_df.groupby(
            'Date'
        )['Quantity_Sold'].sum().reset_index()

        daily_sales.columns = ['ds', 'y']

        model = Prophet(
            yearly_seasonality=True,
            weekly_seasonality=True,
            daily_seasonality=False,
            seasonality_mode='multiplicative',
            changepoint_prior_scale=0.15
        )

        model.add_country_holidays(
            country_name='AE'
        )

        model.fit(daily_sales)

        future = model.make_future_dataframe(
            periods=prediction_days
        )

        forecast = model.predict(future)

        st.subheader("Forecast Data")

        st.dataframe(
            forecast[
                [
                    'ds',
                    'yhat',
                    'yhat_lower',
                    'yhat_upper'
                ]
            ].tail(prediction_days)
        )

        st.subheader("Forecast Chart")

        fig1 = model.plot(forecast)

        st.pyplot(fig1)

        st.subheader("Forecast Components")

        fig2 = model.plot_components(forecast)

        st.pyplot(fig2)

# =========================================================
# TAB 2 - XGBOOST SALES PREDICTION
# =========================================================

with tabs[1]:

    st.header("🤖 XGBoost Sales Prediction")

    st.write(
        "Predict vehicle sales using business factors."
    )

    emirates = sorted(
        master_df['Emirate'].dropna().unique()
    )

    brands = sorted(
        master_df['Brand'].dropna().unique()
    )

    segments = sorted(
        master_df['Segment'].dropna().unique()
    )

    col1, col2 = st.columns(2)

    with col1:

        selected_emirate = st.selectbox(
            "Select Emirate",
            emirates
        )

        selected_brand = st.selectbox(
            "Select Brand",
            brands
        )

        selected_segment = st.selectbox(
            "Select Segment",
            segments
        )

        fuel_price = st.number_input(
            "Fuel Price",
            value=2.75
        )

    with col2:

        temperature = st.number_input(
            "Temperature",
            value=35.0
        )

        promotion = st.selectbox(
            "Promotion Active",
            [0, 1]
        )

        page_views = st.number_input(
            "Page Views",
            value=1000
        )

        whatsapp_clicks = st.number_input(
            "WhatsApp Clicks",
            value=100
        )

    if st.button("Predict Sales"):

        # TEMP DUMMY PREDICTION
        # Replace later with XGBoost model

        prediction = (
            fuel_price * 2 +
            temperature * 0.5 +
            page_views * 0.01 +
            whatsapp_clicks * 0.1
        )

        prediction = round(prediction)

        st.success(
            f"Predicted Sales Quantity: {prediction}"
        )

# =========================================================
# TAB 3 - CUSTOMER SEGMENTATION
# =========================================================

with tabs[2]:

    st.header("👥 Customer Segmentation")

    st.write(
        "Predict customer buying segment."
    )

    col1, col2 = st.columns(2)

    with col1:

        age = st.slider(
            "Customer Age",
            18,
            70,
            30
        )

        income = st.number_input(
            "Monthly Income AED",
            value=15000
        )

        marital_status = st.selectbox(
            "Marital Status",
            [
                "Single",
                "Married"
            ]
        )

    with col2:

        preferred_segment = st.selectbox(
            "Preferred Vehicle Segment",
            segments
        )

        finance_used = st.selectbox(
            "Finance Used",
            [
                "Yes",
                "No"
            ]
        )

        payment_mode = st.selectbox(
            "Payment Mode",
            [
                "Cash",
                "Bank Finance"
            ]
        )

    if st.button("Predict Customer Segment"):

        # TEMP DUMMY LOGIC
        # Replace later with ML model

        if income > 30000:
            segment_prediction = "Luxury Buyer"

        elif preferred_segment == "SUV":
            segment_prediction = "Family SUV Buyer"

        elif finance_used == "Yes":
            segment_prediction = "Finance Dependent Buyer"

        else:
            segment_prediction = "Budget Buyer"

        st.success(
            f"Predicted Customer Segment: {segment_prediction}"
        )

# =========================================================
# TAB 4 - BUSINESS ANALYTICS
# =========================================================

with tabs[3]:

    st.header("📊 UAE Automotive Analytics Dashboard")

    st.subheader("Monthly Sales Trend")

    monthly_sales = master_df.groupby(
        'Month'
    )['Quantity_Sold'].sum().reset_index()

    fig = px.line(
        monthly_sales,
        x='Month',
        y='Quantity_Sold',
        markers=True
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.subheader("Revenue by Emirate")

    emirate_revenue = master_df.groupby(
        'Emirate'
    )['Revenue_AED'].sum().reset_index()

    fig2 = px.bar(
        emirate_revenue,
        x='Emirate',
        y='Revenue_AED'
    )

    st.plotly_chart(
        fig2,
        use_container_width=True
    )

    st.subheader("Top Vehicle Brands")

    brand_sales = master_df.groupby(
        'Brand'
    )['Quantity_Sold'].sum().reset_index()

    brand_sales = brand_sales.sort_values(
        by='Quantity_Sold',
        ascending=False
    ).head(10)

    fig3 = px.bar(
        brand_sales,
        x='Brand',
        y='Quantity_Sold'
    )

    st.plotly_chart(
        fig3,
        use_container_width=True
    )

    st.subheader("Promotion Impact")

    promo_sales = master_df.groupby(
        'Promotion_Active'
    )['Quantity_Sold'].mean().reset_index()

    fig4 = px.bar(
        promo_sales,
        x='Promotion_Active',
        y='Quantity_Sold'
    )

    st.plotly_chart(
        fig4,
        use_container_width=True
    )

    st.subheader("Fuel Price vs Sales")

    fig5 = px.scatter(
        master_df,
        x='Super_98_AED_Litre',
        y='Quantity_Sold'
    )

    st.plotly_chart(
        fig5,
        use_container_width=True
    )