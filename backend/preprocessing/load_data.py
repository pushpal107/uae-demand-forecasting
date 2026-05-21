import pandas as pd


vehicle_df = pd.read_csv(
    "datasets/csv/Vehicle_Master.csv"
)

dealer_df = pd.read_csv(
    "datasets/csv/Dealer_Master.csv"
)

customer_df = pd.read_csv(
    "datasets/csv/Customer_Master.csv"
)

sales_df = pd.read_csv(
    "datasets/csv/Sales_2025.csv"
)

inventory_df = pd.read_csv(
    "datasets/csv/Inventory_2025.csv"
)

leads_df = pd.read_csv(
    "datasets/csv/Leads_2025.csv"
)

promotions_df = pd.read_csv(
    "datasets/csv/Promotions_2025.csv"
)

web_df = pd.read_csv(
    "datasets/csv/Web_Engagement_2025.csv"
)

fuel_df = pd.read_csv(
    "datasets/csv/Fuel_Prices_2025.csv"
)

weather_df = pd.read_csv(
    "datasets/csv/Weather_2025.csv"
)

holiday_df = pd.read_csv(
    "datasets/csv/Holiday_Event_2025.csv"
)

forecast_df = pd.read_csv(
    "datasets/csv/Forecast_2026.csv"
)

relationships_df = pd.read_csv(
    "datasets/csv/Data_Relationships.csv"
)


print("Vehicle:", vehicle_df.shape)
print("Dealer:", dealer_df.shape)
print("Customer:", customer_df.shape)
print("Sales:", sales_df.shape)
print("Inventory:", inventory_df.shape)
print("Leads:", leads_df.shape)
print("Promotions:", promotions_df.shape)
print("Web:", web_df.shape)
print("Fuel:", fuel_df.shape)
print("Weather:", weather_df.shape)
print("Holiday:", holiday_df.shape)
print("Forecast:", forecast_df.shape)
print("Relationships:", relationships_df.shape)