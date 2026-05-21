import pandas as pd


sales_df = pd.read_csv(
    "datasets/csv/Sales_2025.csv"
)


sales_df.drop_duplicates(inplace=True)


sales_df['Date'] = pd.to_datetime(
    sales_df['Date'],
    errors='coerce'
)


sales_df.dropna(inplace=True)


sales_df = sales_df[
    sales_df['Quantity_Sold'] > 0
]


sales_df = sales_df[
    sales_df['Selling_Price_AED'] > 0
]


sales_df.to_csv(
    "datasets/csv/Sales_2025_Cleaned.csv",
    index=False
)


print("CLEANING COMPLETED")
print(sales_df.shape)