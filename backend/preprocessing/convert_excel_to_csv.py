import pandas as pd
import os


excel_files = {
    "Vehicle_Master.xlsx": "Vehicle_Master.csv",
    "Dealer_Master.xlsx": "Dealer_Master.csv",
    "Customer_Master.xlsx": "Customer_Master.csv",
    "Sales_2025.xlsx": "Sales_2025.csv",
    "Inventory_2025.xlsx": "Inventory_2025.csv",
    "Leads_2025.xlsx": "Leads_2025.csv",
    "Promotions_2025.xlsx": "Promotions_2025.csv",
    "Web_Engagement_2025.xlsx": "Web_Engagement_2025.csv",
    "Fuel_Prices_2025.xlsx": "Fuel_Prices_2025.csv",
    "Weather_2025.xlsx": "Weather_2025.csv",
    "Holiday_Event_2025.xlsx": "Holiday_Event_2025.csv",
    "Forecast_2026.xlsx": "Forecast_2026.csv",
    "Data_Relationships.xlsx": "Data_Relationships.csv"
}


input_folder = "datasets/excel"
output_folder = "datasets/csv"


os.makedirs(output_folder, exist_ok=True)


for excel_file, csv_file in excel_files.items():

    excel_path = os.path.join(input_folder, excel_file)

    csv_path = os.path.join(output_folder, csv_file)

    df = pd.read_excel(excel_path)

    df.to_csv(csv_path, index=False)

    print(f"Converted: {excel_file} -> {csv_file}")


print("\nAll files converted successfully.")