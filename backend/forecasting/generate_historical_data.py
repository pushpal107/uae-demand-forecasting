import pandas as pd
import numpy as np

df_2025 = pd.read_csv(
    "datasets/csv/Master_Training_Dataset.csv"
)

print(df_2025.shape)

df_2025['Date'] = pd.to_datetime(
    df_2025['Date']
)

def generate_historical_year(
    df,
    target_year,
    sales_factor,
    revenue_factor,
    engagement_factor
):
    
    historical_df = df.copy()

    # Shift year
    historical_df['Date'] = historical_df[
        'Date'
    ].apply(
        lambda x: x.replace(year=target_year)
    )

    # Adjust quantity sold
    historical_df['Quantity_Sold'] = (
        historical_df['Quantity_Sold'] *
        sales_factor
    ).astype(int)

    # Adjust revenue
    historical_df['Revenue_AED'] = (
        historical_df['Revenue_AED'] *
        revenue_factor
    )

    # Adjust web engagement
    web_columns = [
        'Page_Views',
        'Test_Drive_Clicks',
        'WhatsApp_Clicks'
    ]

    for col in web_columns:

        if col in historical_df.columns:

            historical_df[col] = (
                historical_df[col] *
                engagement_factor
            )

    # Regenerate date features
    historical_df['Year'] = target_year

    historical_df['Month'] = historical_df[
        'Date'
    ].dt.month

    historical_df['Quarter'] = historical_df[
        'Date'
    ].dt.quarter

    historical_df['Weekday'] = historical_df[
        'Date'
    ].dt.day_name()

    return historical_df

df_2024 = generate_historical_year(
    df_2025,
    target_year=2024,
    sales_factor=0.93,
    revenue_factor=0.95,
    engagement_factor=0.90
)

df_2023 = generate_historical_year(
    df_2025,
    target_year=2023,
    sales_factor=0.87,
    revenue_factor=0.90,
    engagement_factor=0.82
)

df_2022 = generate_historical_year(
    df_2025,
    target_year=2022,
    sales_factor=0.80,
    revenue_factor=0.85,
    engagement_factor=0.75
)

historical_df = pd.concat(
    [
        df_2022,
        df_2023,
        df_2024,
        df_2025
    ],
    ignore_index=True
)

historical_df = historical_df.sort_values(
    by='Date'
)

np.random.seed(42)

noise = np.random.normal(
    loc=1.0,
    scale=0.08,
    size=len(historical_df)
)

historical_df['Quantity_Sold'] = (
    historical_df['Quantity_Sold'] *
    noise
).astype(int)

historical_df['Quantity_Sold'] = historical_df[
    'Quantity_Sold'
].clip(lower=1)

historical_df.to_csv(
    "datasets/csv/Historical_Sales_2022_2025.csv",
    index=False
)

print(
    "\nMULTI-YEAR HISTORICAL DATASET CREATED"
)

print(historical_df.shape)

print(
    historical_df[['Date', 'Quantity_Sold']]
    .head()
)