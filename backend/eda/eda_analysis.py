import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px

master_df = pd.read_csv(
    "datasets/csv/Master_Training_Dataset.csv"
)

print(master_df.shape)

print(master_df.head())

monthly_sales = master_df.groupby(
    'Month'
)['Quantity_Sold'].sum().reset_index()


plt.figure(figsize=(10, 5))

sns.lineplot(
    data=monthly_sales,
    x='Month',
    y='Quantity_Sold',
    marker='o'
)

plt.title("Monthly Vehicle Sales Trend")

plt.xlabel("Month")

plt.ylabel("Quantity Sold")

plt.savefig(
    "eda_outputs/monthly_sales_trend.png"
)

# plt.show()

monthly_revenue = master_df.groupby(
    'Month'
)['Revenue_AED'].sum().reset_index()


plt.figure(figsize=(10, 5))

sns.barplot(
    data=monthly_revenue,
    x='Month',
    y='Revenue_AED'
)

plt.title("Monthly Revenue Trend")

plt.xlabel("Month")

plt.ylabel("Revenue AED")

plt.xticks(rotation=45)

plt.savefig(
    "eda_outputs/monthly_revenue_trend.png"
)

# plt.show()

emirate_sales = master_df.groupby(
    'Emirate'
)['Quantity_Sold'].sum().reset_index()


plt.figure(figsize=(10, 5))

sns.barplot(
    data=emirate_sales,
    x='Emirate',
    y='Quantity_Sold'
)

plt.title("Emirate Wise Sales")

plt.xticks(rotation=45)

plt.savefig(
    "eda_outputs/emirate_sales.png"
)

# plt.show()

brand_sales = master_df.groupby(
    'Brand'
)['Quantity_Sold'].sum().reset_index()


brand_sales = brand_sales.sort_values(
    by='Quantity_Sold',
    ascending=False
).head(10)


plt.figure(figsize=(12, 6))

sns.barplot(
    data=brand_sales,
    x='Brand',
    y='Quantity_Sold'
)

plt.title("Top 10 Vehicle Brands")

plt.xticks(rotation=45)

plt.savefig(
    "eda_outputs/top_brands.png"
)

# plt.show()

segment_sales = master_df.groupby(
    'Segment'
)['Quantity_Sold'].sum().reset_index()


plt.figure(figsize=(10, 5))

sns.barplot(
    data=segment_sales,
    x='Segment',
    y='Quantity_Sold'
)

plt.title("Vehicle Segment Demand")

plt.xticks(rotation=45)

plt.savefig(
    "eda_outputs/segment_demand.png"
)

# plt.show()

promotion_effect = master_df.groupby(
    'Promotion_Active'
)['Quantity_Sold'].mean().reset_index()


plt.figure(figsize=(6, 5))

sns.barplot(
    data=promotion_effect,
    x='Promotion_Active',
    y='Quantity_Sold'
)

plt.title("Promotion Impact on Sales")

plt.savefig(
    "eda_outputs/promotion_impact.png"
)

# plt.show()

plt.figure(figsize=(8, 5))

sns.scatterplot(
    data=master_df,
    x='Page_Views',
    y='Quantity_Sold'
)

plt.title(
    "Page Views vs Quantity Sold"
)

plt.savefig(
    "eda_outputs/web_vs_sales.png"
)

# plt.show()

plt.figure(figsize=(8, 5))

sns.scatterplot(
    data=master_df,
    x='Super_98_AED_Litre',
    y='Quantity_Sold'
)

plt.title(
    "Fuel Price vs Quantity Sold"
)

plt.savefig(
    "eda_outputs/fuel_vs_sales.png"
)

# plt.show()

numeric_df = master_df.select_dtypes(
    include=['number']
)


plt.figure(figsize=(15, 10))

sns.heatmap(
    numeric_df.corr(),
    cmap='coolwarm'
)

plt.title("Feature Correlation Heatmap")

plt.savefig(
    "eda_outputs/correlation_heatmap.png"
)

# plt.show()

summary_stats = master_df.describe()

summary_stats.to_csv(
    "eda_outputs/summary_statistics.csv"
)

print(summary_stats)