import pandas as pd


sales_df = pd.read_csv(
    "datasets/csv/Sales_2025.csv"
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


missing_vehicle_ids = sales_df[
    ~sales_df['Vehicle_ID'].isin(
        vehicle_df['Vehicle_ID']
    )
]

missing_customer_ids = sales_df[
    ~sales_df['Customer_ID'].isin(
        customer_df['Customer_ID']
    )
]

missing_dealer_ids = sales_df[
    ~sales_df['Dealer_ID'].isin(
        dealer_df['Dealer_ID']
    )
]


print(
    "Missing Vehicle IDs:",
    len(missing_vehicle_ids)
)

print(
    "Missing Customer IDs:",
    len(missing_customer_ids)
)

print(
    "Missing Dealer IDs:",
    len(missing_dealer_ids)
)