import pandas as pd


sales_df = pd.read_csv(
    "datasets/csv/Sales_2025.csv"
)

print("\nCOLUMNS:\n")
print(sales_df.columns)

print("\nDATA TYPES:\n")
print(sales_df.dtypes)

print("\nMISSING VALUES:\n")
print(sales_df.isnull().sum())

print("\nSAMPLE DATA:\n")
print(sales_df.head())