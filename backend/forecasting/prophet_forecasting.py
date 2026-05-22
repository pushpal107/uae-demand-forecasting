# import pandas as pd
# from prophet import Prophet
# from prophet.make_holidays import make_holidays_df
# import matplotlib
# import matplotlib.pyplot as plt

# matplotlib.use('Agg')

# # --- Load & prepare ---
# df = pd.read_csv("datasets/csv/Forecasting_Dataset.csv")
# df['ds'] = pd.to_datetime(df['ds'])

# # Fix 2: Cap outliers
# df['y'] = df['y'].clip(lower=45, upper=132)

# # Fix 4: Logistic growth bounds
# df['cap'] = 142
# df['floor'] = 40

# # Fix 5: Indian holidays
# india_holidays = make_holidays_df(
#     year_list=[2025, 2026], country='IN'
# )

# # Fix 1 + 3 + 4: Model config
# model = Prophet(
#     growth='logistic',
#     yearly_seasonality=True,
#     weekly_seasonality=False,       # Fix 3
#     daily_seasonality=False,
#     changepoint_prior_scale=0.01,   # Fix 1
#     seasonality_prior_scale=10,
#     holidays=india_holidays         # Fix 5
# )

# model.fit(df)

# # Future with bounds
# future = model.make_future_dataframe(periods=90)
# future['cap'] = 142
# future['floor'] = 40

# forecast = model.predict(future)

# print(forecast[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].tail(10))

# forecast.to_csv("datasets/csv/Prophet_Forecast_Fixed.csv", index=False)

# # Plot
# fig = model.plot(forecast)
# plt.title("Vehicle Demand Forecast (Fixed)")
# plt.savefig("eda_outputs/prophet_forecast_fixed.png")

# fig2 = model.plot_components(forecast)
# plt.savefig("eda_outputs/prophet_components_fixed.png")

# print("\nFIXED PROPHET FORECAST GENERATED")


import pandas as pd

from prophet import Prophet

import matplotlib
matplotlib.use('Agg')

import matplotlib.pyplot as plt

df = pd.read_csv(
    "datasets/csv/Forecasting_Dataset.csv"
)

print(df.head())

df['ds'] = pd.to_datetime(
    df['ds']
)

model = Prophet(
    yearly_seasonality=True,
    weekly_seasonality=True,
    daily_seasonality=False,
    seasonality_mode='multiplicative',
    changepoint_prior_scale=0.15
)

model.add_country_holidays(
    country_name='AE'
)

model.fit(df)

future = model.make_future_dataframe(
    periods=30,
    freq='D'
)

forecast = model.predict(
    future
)

forecast_output = forecast[
    [
        'ds',
        'yhat',
        'yhat_lower',
        'yhat_upper',
        'trend',
        'weekly',
        'yearly'
    ]
].copy()

# Merge actual sales values
forecast_output = forecast_output.merge(
    df,
    on='ds',
    how='left'
)

print(forecast_output.head())

forecast_output.to_csv(
    "forecast_outputs/Prophet_Forecast.csv",
    index=False
)

print(
    "\nPROPHET FORECAST CSV SAVED"
)

fig1 = model.plot(
    forecast
)

plt.title(
    "UAE Automotive Demand Forecast"
)

plt.savefig(
    "forecast_outputs/prophet_forecast.png"
)

plt.close()

fig2 = model.plot_components(
    forecast
)

plt.savefig(
    "forecast_outputs/prophet_components.png"
)

plt.close()

print(
    forecast_output.tail(90)
)