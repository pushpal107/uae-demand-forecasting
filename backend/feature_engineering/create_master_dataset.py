import pandas as pd
import numpy as np

# =========================================================
# LOAD DATASETS
# =========================================================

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

# =========================================================
# FIX EXCEL SERIAL DATES
# =========================================================

# SALES DATE
sales_df['Date'] = pd.to_datetime(
    sales_df['Date'],
    unit='D',
    origin='1899-12-30',
    errors='coerce'
)

# WEB DATE
web_df['Date'] = pd.to_datetime(
    web_df['Date'],
    unit='D',
    origin='1899-12-30',
    errors='coerce'
)

# HOLIDAY DATE
holiday_df['Date'] = pd.to_datetime(
    holiday_df['Date'],
    unit='D',
    origin='1899-12-30',
    errors='coerce'
)

# PROMOTION DATES
promotions_df['Start_Date'] = pd.to_datetime(
    promotions_df['Start_Date'],
    unit='D',
    origin='1899-12-30',
    errors='coerce'
)

promotions_df['End_Date'] = pd.to_datetime(
    promotions_df['End_Date'],
    unit='D',
    origin='1899-12-30',
    errors='coerce'
)

# WEATHER MONTH
weather_df['Month_Date'] = pd.to_datetime(
    weather_df['Month'],
    unit='D',
    origin='1899-12-30',
    errors='coerce'
)

weather_df['Month'] = weather_df[
    'Month_Date'
].dt.month

# FUEL MONTH
fuel_df['Month_Date'] = pd.to_datetime(
    fuel_df['Month'],
    unit='D',
    origin='1899-12-30',
    errors='coerce'
)

fuel_df['Month'] = fuel_df[
    'Month_Date'
].dt.month

# =========================================================
# CLEAN STRING COLUMNS
# =========================================================

master_clean_columns = [
    sales_df,
    vehicle_df,
    customer_df,
    dealer_df,
    weather_df,
    fuel_df,
    promotions_df,
    web_df,
    holiday_df
]

for df in master_clean_columns:

    for col in df.columns:

        if df[col].dtype == 'object':

            df[col] = (
                df[col]
                .astype(str)
                .str.strip()
            )

# =========================================================
# CREATE TIME FEATURES
# =========================================================

sales_df['Year'] = sales_df['Date'].dt.year

sales_df['Month'] = sales_df['Date'].dt.month

sales_df['Quarter'] = sales_df['Date'].dt.quarter

sales_df['Weekday'] = sales_df['Date'].dt.day_name()

sales_df['Day'] = sales_df['Date'].dt.day

sales_df['WeekOfYear'] = sales_df['Date'].dt.isocalendar().week

sales_df['Is_Weekend'] = sales_df[
    'Weekday'
].isin(
    ['Saturday', 'Sunday']
).astype(int)

# =========================================================
# STANDARDIZE EMIRATE
# =========================================================

sales_df['Emirate'] = (
    sales_df['Emirate']
    .str.lower()
)

weather_df['Emirate'] = (
    weather_df['Emirate']
    .str.lower()
)

dealer_df['Emirate'] = (
    dealer_df['Emirate']
    .str.lower()
)

customer_df['Emirate'] = (
    customer_df['Emirate']
    .str.lower()
)

web_df['Emirate'] = (
    web_df['Emirate']
    .str.lower()
)

# =========================================================
# MERGE VEHICLE DATA
# =========================================================

master_df = sales_df.merge(
    vehicle_df,
    on='Vehicle_ID',
    how='left'
)

print("After vehicle merge:", master_df.shape)

# =========================================================
# MERGE CUSTOMER DATA
# =========================================================

master_df = master_df.merge(
    customer_df,
    on='Customer_ID',
    how='left',
    suffixes=('', '_customer')
)

print("After customer merge:", master_df.shape)

# =========================================================
# MERGE DEALER DATA
# =========================================================

master_df = master_df.merge(
    dealer_df,
    on='Dealer_ID',
    how='left',
    suffixes=('', '_dealer')
)

print("After dealer merge:", master_df.shape)

# =========================================================
# MERGE WEATHER
# =========================================================

master_df = master_df.merge(
    weather_df,
    on=['Month', 'Emirate'],
    how='left'
)

print("After weather merge:", master_df.shape)

# =========================================================
# MERGE FUEL
# =========================================================

master_df = master_df.merge(
    fuel_df,
    on='Month',
    how='left'
)

print("After fuel merge:", master_df.shape)

# =========================================================
# WEB AGGREGATION
# =========================================================

web_df['Month'] = web_df['Date'].dt.month

web_agg = web_df.groupby(
    ['Vehicle_ID', 'Month']
).agg({
    'Page_Views': 'sum',
    'Test_Drive_Clicks': 'sum',
    'WhatsApp_Clicks': 'sum',
    'Avg_Time_on_Page_Sec': 'mean',
    'Bounce_Rate_%': 'mean'
}).reset_index()

master_df = master_df.merge(
    web_agg,
    on=['Vehicle_ID', 'Month'],
    how='left'
)

print("After web merge:", master_df.shape)

# =========================================================
# PROMOTION FEATURE
# =========================================================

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

# =========================================================
# HOLIDAY FEATURE
# =========================================================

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

# =========================================================
# BUSINESS FEATURES
# =========================================================

master_df['Revenue_AED'] = (
    master_df['Quantity_Sold'] *
    master_df['Selling_Price_AED']
)

master_df['Net_Revenue_AED'] = (
    master_df['Revenue_AED'] -
    master_df['Discount_AED']
)

master_df['Discount_Percentage'] = (
    master_df['Discount_AED'] /
    (
        master_df['Selling_Price_AED'] + 1
    )
)

# =========================================================
# HANDLE NULLS
# =========================================================

# NUMERIC
numeric_cols = master_df.select_dtypes(
    include=['number']
).columns

master_df[numeric_cols] = master_df[
    numeric_cols
].fillna(0)

# CATEGORICAL
categorical_cols = master_df.select_dtypes(
    include=['object']
).columns

master_df[categorical_cols] = master_df[
    categorical_cols
].fillna('Unknown')

# DATETIME
datetime_cols = master_df.select_dtypes(
    include=['datetime64[ns]']
).columns

for col in datetime_cols:

    master_df[col] = master_df[
        col
    ].fillna(
        pd.Timestamp('2025-01-01')
    )

# =========================================================
# REMOVE DUPLICATES
# =========================================================

master_df.drop_duplicates(
    inplace=True
)

# =========================================================
# SORT DATA
# =========================================================

master_df = master_df.sort_values(
    by='Date'
)

# =========================================================
# FINAL OUTPUT
# =========================================================

print("\nFINAL DATASET SHAPE")
print(master_df.shape)

print("\nFINAL DATASET SAMPLE")
print(master_df.head())

master_df.to_csv(
    "datasets/csv/Master_Training_Dataset.csv",
    index=False
)

print(
    "\nMASTER TRAINING DATASET CREATED SUCCESSFULLY"
)