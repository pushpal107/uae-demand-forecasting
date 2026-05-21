import pandas as pd

sales_df = pd.read_csv(
    "datasets/csv/Sales_2025_Cleaned.csv"
)

print(sales_df['Date'].head(20))