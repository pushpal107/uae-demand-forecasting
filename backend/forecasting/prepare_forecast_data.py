# import pandas as pd

# df = pd.read_csv(
#     "datasets/csv/Master_Training_Dataset.csv"
# )

# print(df.shape)

# print(df.head())

# df['Date'] = pd.to_datetime(
#     df['Date']
# )

# daily_sales = df.groupby(
#     'Date'
# )['Quantity_Sold'].sum().reset_index()

# daily_sales = daily_sales.rename(
#     columns={
#         'Date': 'ds',
#         'Quantity_Sold': 'y'
#     }
# )

# daily_sales = daily_sales.sort_values(
#     by='ds'
# )

# daily_sales.to_csv(
#     "datasets/csv/Forecasting_Dataset.csv",
#     index=False
# )

# print(
#     "\nFORECASTING DATASET CREATED"
# )

# print(daily_sales.head())


import pandas as pd

df = pd.read_csv(
    "datasets/csv/Historical_Sales_2022_2025.csv"
)

print(df.shape)

df['Date'] = pd.to_datetime(
    df['Date']
)

forecast_df = df.groupby(
    'Date'
).agg({
    'Quantity_Sold': 'sum'
}).reset_index()

forecast_df.columns = [
    'ds',
    'y'
]

forecast_df = forecast_df.sort_values(
    by='ds'
)

forecast_df = forecast_df[
    forecast_df['y'] > 0
]

print(forecast_df.head())

print(forecast_df.tail())

print(forecast_df.shape)

forecast_df.to_csv(
    "datasets/csv/Forecasting_Dataset.csv",
    index=False
)

print(
    "\nFORECASTING DATASET CREATED SUCCESSFULLY"
)