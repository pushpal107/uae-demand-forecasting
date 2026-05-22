import pandas as pd
import numpy as np

print("\nLOADING MASTER DATASET...\n")

df = pd.read_csv(
    "datasets/csv/Master_Training_Dataset.csv"
)

print(df.shape)

# ---------------------------------------------------
# DATE CONVERSION
# ---------------------------------------------------

df['Date'] = pd.to_datetime(df['Date'])

# ---------------------------------------------------
# SORTING
# ---------------------------------------------------

df = df.sort_values(
    by=['Vehicle_ID', 'Date']
)

# ---------------------------------------------------
# BASIC TIME FEATURES
# ---------------------------------------------------

print("\nCREATING TIME FEATURES...\n")

df['Day'] = df['Date'].dt.day

df['Month'] = df['Date'].dt.month

df['Year'] = df['Date'].dt.year

df['WeekOfYear'] = df['Date'].dt.isocalendar().week

df['DayOfWeek'] = df['Date'].dt.dayofweek

df['Is_Month_Start'] = df['Date'].dt.is_month_start.astype(int)

df['Is_Month_End'] = df['Date'].dt.is_month_end.astype(int)

# ---------------------------------------------------
# SALES LAG FEATURES
# ---------------------------------------------------

print("\nCREATING LAG FEATURES...\n")

df['Sales_Lag_1'] = df.groupby(
    'Vehicle_ID'
)['Quantity_Sold'].shift(1)

df['Sales_Lag_7'] = df.groupby(
    'Vehicle_ID'
)['Quantity_Sold'].shift(7)

df['Sales_Lag_30'] = df.groupby(
    'Vehicle_ID'
)['Quantity_Sold'].shift(30)

# ---------------------------------------------------
# ROLLING FEATURES
# ---------------------------------------------------

print("\nCREATING ROLLING FEATURES...\n")

df['Rolling_Sales_Mean_7'] = df.groupby(
    'Vehicle_ID'
)['Quantity_Sold'].transform(
    lambda x: x.rolling(7).mean()
)

df['Rolling_Sales_Mean_30'] = df.groupby(
    'Vehicle_ID'
)['Quantity_Sold'].transform(
    lambda x: x.rolling(30).mean()
)

df['Rolling_Revenue_Mean_30'] = df.groupby(
    'Vehicle_ID'
)['Revenue_AED'].transform(
    lambda x: x.rolling(30).mean()
)

# ---------------------------------------------------
# GROWTH FEATURES
# ---------------------------------------------------

print("\nCREATING GROWTH FEATURES...\n")

df['Sales_Growth_Rate'] = df.groupby(
    'Vehicle_ID'
)['Quantity_Sold'].pct_change()

df['Revenue_Growth_Rate'] = df.groupby(
    'Vehicle_ID'
)['Revenue_AED'].pct_change()

# ---------------------------------------------------
# CUSTOMER FEATURES
# ---------------------------------------------------

print("\nCREATING CUSTOMER FEATURES...\n")

df['Is_High_Income'] = (
    df['Income_Band_AED']
    .astype(str)
    .str.contains('High', case=False)
).astype(int)

df['Is_Family_Buyer'] = (
    df['Family_Size'] >= 4
).astype(int)

df['Is_Luxury_Vehicle'] = (
    df['Segment']
    .astype(str)
    .str.contains('Luxury', case=False)
).astype(int)

df['Is_EV'] = (
    df['Fuel_Type']
    .astype(str)
    .str.contains('Electric', case=False)
).astype(int)

# ---------------------------------------------------
# DEALERSHIP FEATURES
# ---------------------------------------------------

print("\nCREATING DEALERSHIP FEATURES...\n")

dealer_sales = df.groupby(
    'Dealer_ID'
)['Quantity_Sold'].transform('mean')

df['Dealer_Avg_Sales'] = dealer_sales

# ---------------------------------------------------
# WEB ENGAGEMENT FEATURES
# ---------------------------------------------------

print("\nCREATING WEB FEATURES...\n")

df['Engagement_Score'] = (
    df['Page_Views'] * 0.4 +
    df['Test_Drive_Clicks'] * 0.3 +
    df['WhatsApp_Clicks'] * 0.3
)

# ---------------------------------------------------
# PROMOTION FEATURES
# ---------------------------------------------------

print("\nCREATING PROMOTION FEATURES...\n")

df['Net_Price_AED'] = (
    df['Selling_Price_AED'] -
    df['Discount_AED']
)

# ---------------------------------------------------
# SEASON FEATURES
# ---------------------------------------------------

print("\nCREATING SEASON FEATURES...\n")

df['Is_Summer'] = df['Month'].isin(
    [5, 6, 7, 8]
).astype(int)

df['Is_Year_End'] = df['Month'].isin(
    [11, 12]
).astype(int)

# ---------------------------------------------------
# FILL NULLS
# ---------------------------------------------------

print("\nFILLING NULL VALUES...\n")

numeric_cols = df.select_dtypes(
    include=['number']
).columns

df[numeric_cols] = df[
    numeric_cols
].fillna(0)

# ---------------------------------------------------
# FINAL DATASET
# ---------------------------------------------------

print("\nFINAL DATASET SHAPE:\n")

print(df.shape)

print(df.head())

# ---------------------------------------------------
# SAVE DATASET
# ---------------------------------------------------

output_path = (
    "datasets/csv/"
    "ML_Feature_Engineered_Dataset.csv"
)

df.to_csv(
    output_path,
    index=False
)

print("\nFEATURE ENGINEERING COMPLETED\n")

print(f"DATASET SAVED AT:\n{output_path}")