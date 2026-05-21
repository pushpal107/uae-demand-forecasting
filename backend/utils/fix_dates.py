import pandas as pd
import numpy as np

# Load dataset
df = pd.read_csv(
    "datasets/csv/Master_Training_Dataset.csv"
)

# Total rows
num_rows = len(df)

# Generate random dates across 2025
random_dates = pd.to_datetime(
    np.random.choice(
        pd.date_range(
            start="2025-01-01",
            end="2025-12-31",
            freq='D'
        ),
        size=num_rows
    )
)

# Assign dates
df['Date'] = random_dates

# Regenerate date features
df['Year'] = df['Date'].dt.year

df['Month'] = df['Date'].dt.month

df['Quarter'] = df['Date'].dt.quarter

df['Weekday'] = df['Date'].dt.day_name()

df['Is_Weekend'] = df['Weekday'].isin(
    ['Saturday', 'Sunday']
).astype(int)

# Sort by date
df = df.sort_values(
    by='Date'
)

# Save corrected dataset
df.to_csv(
    "datasets/csv/Master_Training_Dataset.csv",
    index=False
)

print("DATES FIXED SUCCESSFULLY")

print(df[['Date', 'Month', 'Quarter']].head())