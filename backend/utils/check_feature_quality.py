import pandas as pd

df = pd.read_csv(
    "datasets/csv/Master_Training_Dataset.csv"
)

columns_to_check = [
    'Avg_Temperature_C',
    'Humidity_%',
    'Super_98_AED_Litre',
    'Page_Views',
    'Test_Drive_Clicks',
    'WhatsApp_Clicks'
]

for col in columns_to_check:

    print("\n====================")
    print(col)
    print("====================")

    print(df[col].describe())

    print("\nZero Count:")
    print((df[col] == 0).sum())