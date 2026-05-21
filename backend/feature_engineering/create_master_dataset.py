import pandas as pd
import numpy as np

sales_df = pd.read_csv(
    "datasets/csv/Sales_2025_Cleaned.csv"
)

vehicle_df = pd.read_csv(
    "datasets/csv/Vehicle_Master.csv"
)

customer_df = pd.read_csv(
    "datasets/csv/Customer_Master.csv"
)

dealer_df = pd.read_csv(
    "datasets/csv/Dealer_Master.csv"
)

weather_df = pd.read_csv(
    "datasets/csv/Weather_2025.csv"
)

fuel_df = pd.read_csv(
    "datasets/csv/Fuel_Prices_2025.csv"
)

promotions_df = pd.read_csv(
    "datasets/csv/Promotions_2025.csv"
)

web_df = pd.read_csv(
    "datasets/csv/Web_Engagement_2025.csv"
)

holiday_df = pd.read_csv(
    "datasets/csv/Holiday_Event_2025.csv"
)

sales_df['Date'] = pd.to_datetime(
    sales_df['Date'],
    format='%Y-%m-%d',
    errors='coerce'
)

web_df['Date'] = pd.to_datetime(
    web_df['Date'],
    format='%Y-%m-%d',
    errors='coerce'
)

holiday_df['Date'] = pd.to_datetime(
    holiday_df['Date'],
    format='%Y-%m-%d',
    errors='coerce'
)

promotions_df['Start_Date'] = pd.to_datetime(
    promotions_df['Start_Date'],
    format='%Y-%m-%d',
    errors='coerce'
)

promotions_df['End_Date'] = pd.to_datetime(
    promotions_df['End_Date'],
    format='%Y-%m-%d',
    errors='coerce'
)

sales_df['Year'] = sales_df['Date'].dt.year

sales_df['Month'] = sales_df['Date'].dt.month

sales_df['Quarter'] = sales_df['Date'].dt.quarter

sales_df['Weekday'] = sales_df['Date'].dt.day_name()

sales_df['Is_Weekend'] = sales_df[
    'Weekday'
].isin(
    ['Saturday', 'Sunday']
).astype(int)

master_df = sales_df.merge(
    vehicle_df,
    on='Vehicle_ID',
    how='left'
)

print("After vehicle merge:", master_df.shape)


master_df = master_df.merge(
    customer_df,
    on='Customer_ID',
    how='left',
    suffixes=('', '_customer')
)

print("After customer merge:", master_df.shape)


master_df = master_df.merge(
    dealer_df,
    on='Dealer_ID',
    how='left',
    suffixes=('', '_dealer')
)

print("After dealer merge:", master_df.shape)

weather_df['Month'] = pd.to_datetime(
    weather_df['Month']
).dt.month

fuel_df['Month'] = pd.to_datetime(
    fuel_df['Month']
).dt.month

master_df = master_df.merge(
    weather_df,
    on=['Month', 'Emirate'],
    how='left'
)

print("After weather merge:", master_df.shape)

master_df = master_df.merge(
    fuel_df,
    on='Month',
    how='left'
)

print("After fuel merge:", master_df.shape)

web_df['Month'] = web_df['Date'].dt.month


web_agg = web_df.groupby(
    ['Vehicle_ID', 'Month']
).agg({
    'Page_Views': 'sum',
    'Test_Drive_Clicks': 'sum',
    'WhatsApp_Clicks': 'sum',
    'Avg_Time_on_Page_Sec': 'mean'
}).reset_index()

master_df = master_df.merge(
    web_agg,
    on=['Vehicle_ID', 'Month'],
    how='left'
)

master_df['Promotion_Active'] = 0

for idx, promo in promotions_df.iterrows():

    condition = (
        (master_df['Vehicle_ID'] == promo['Vehicle_ID']) &
        (master_df['Dealer_ID'] == promo['Dealer_ID']) &
        (master_df['Date'] >= promo['Start_Date']) &
        (master_df['Date'] <= promo['End_Date'])
    )

    master_df.loc[
        condition,
        'Promotion_Active'
    ] = 1
    
holiday_df['Holiday_Flag'] = 1

master_df = master_df.merge(
    holiday_df[
        ['Date', 'Holiday_Flag']
    ],
    on='Date',
    how='left'
)

master_df['Holiday_Flag'] = master_df[
    'Holiday_Flag'
].fillna(0)

master_df['Revenue_AED'] = (
    master_df['Quantity_Sold'] *
    master_df['Selling_Price_AED']
)

# # Fill numeric columns
numeric_cols = master_df.select_dtypes(
    include=['number']
).columns

master_df[numeric_cols] = master_df[
    numeric_cols
].fillna(0)


# Fill categorical/text columns
categorical_cols = master_df.select_dtypes(
    include=['object']
).columns

master_df[categorical_cols] = master_df[
    categorical_cols
].fillna('Unknown')


# Fill datetime columns
datetime_cols = master_df.select_dtypes(
    include=['datetime64[ns]']
).columns

for col in datetime_cols:
    master_df[col] = master_df[col].fillna(
        pd.Timestamp('2025-01-01')
    )
    
print(master_df.shape)

print(master_df.head())

print(master_df.columns)

master_df.to_csv(
    "datasets/csv/Master_Training_Dataset.csv",
    index=False
)

print(
    "\nMASTER TRAINING DATASET CREATED SUCCESSFULLY"
)

