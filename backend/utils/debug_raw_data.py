import pandas as pd

# =====================================================
# LOAD FILES
# =====================================================

sales_df = pd.read_csv(
    "datasets/csv/Sales_2025_Cleaned.csv"
)

weather_df = pd.read_csv(
    "datasets/csv/Weather_2025.csv"
)

fuel_df = pd.read_csv(
    "datasets/csv/Fuel_Prices_2025.csv"
)

web_df = pd.read_csv(
    "datasets/csv/Web_Engagement_2025.csv"
)

# =====================================================
# SALES DATA
# =====================================================

print("\n================ SALES =================")
print(sales_df.head())

print("\nSALES DATE SAMPLE")
print(sales_df['Date'].head(10))

# =====================================================
# WEATHER DATA
# =====================================================

print("\n================ WEATHER =================")
print(weather_df.head())

print("\nWEATHER MONTH SAMPLE")
print(weather_df['Month'].head(20))

print("\nWEATHER EMIRATES")
print(weather_df['Emirate'].unique())

# =====================================================
# FUEL DATA
# =====================================================

print("\n================ FUEL =================")
print(fuel_df.head())

print("\nFUEL MONTH SAMPLE")
print(fuel_df['Month'].head(20))

# =====================================================
# WEB DATA
# =====================================================

print("\n================ WEB =================")
print(web_df.head())

print("\nWEB DATE SAMPLE")
print(web_df['Date'].head(20))

print("\nWEB VEHICLE IDS")
print(web_df['Vehicle_ID'].head(20))

# =====================================================
# SALES VEHICLE IDS
# =====================================================

print("\nSALES VEHICLE IDS")
print(sales_df['Vehicle_ID'].head(20))

# =====================================================
# SALES EMIRATES
# =====================================================

print("\nSALES EMIRATES")
print(sales_df['Emirate'].unique())