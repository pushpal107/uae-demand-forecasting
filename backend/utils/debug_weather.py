import pandas as pd

master_df = pd.read_csv(
    "datasets/csv/Master_Training_Dataset.csv"
)

weather_df = pd.read_csv(
    "datasets/csv/Weather_2025.csv"
)

print("\nMASTER EMIRATES")
print(master_df['Emirate'].unique())

print("\nWEATHER EMIRATES")
print(weather_df['Emirate'].unique())

print("\nMASTER MONTHS")
print(master_df['Month'].unique())

print("\nWEATHER MONTH VALUES")
print(weather_df['Month'].head(20))