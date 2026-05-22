import pandas as pd
import numpy as np

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

import matplotlib
matplotlib.use('Agg')

import matplotlib.pyplot as plt

# ============================================
# LOAD PROPHET FORECAST
# ============================================

prophet_df = pd.read_csv(
    "forecast_outputs/Prophet_Forecast.csv"
)

print("\nPROPHET DATA")
print(prophet_df.head())

# ============================================
# LOAD XGBOOST FORECAST
# ============================================

xgb_df = pd.read_csv(
    "forecast_outputs/XGBoost_Forecast.csv"
)

print("\nXGBOOST DATA")
print(xgb_df.head())

# ============================================
# PREPARE DATA
# ============================================

# Prophet columns
# Remove rows where actual values are missing
prophet_df = prophet_df.dropna(
    subset=['y']
)

prophet_actual = prophet_df['y']

prophet_pred = prophet_df['yhat']

# XGBoost columns
xgb_actual = xgb_df['Actual_Sales']
xgb_pred = xgb_df['Predicted_Sales']

# ============================================
# METRICS FUNCTION
# ============================================

def calculate_metrics(actual, predicted):

    mae = mean_absolute_error(
        actual,
        predicted
    )

    rmse = np.sqrt(
        mean_squared_error(
            actual,
            predicted
        )
    )

    r2 = r2_score(
        actual,
        predicted
    )

    mape = np.mean(
        np.abs(
            (actual - predicted) / actual
        )
    ) * 100

    return mae, rmse, r2, mape

# ============================================
# CALCULATE PROPHET METRICS
# ============================================

prophet_mae, prophet_rmse, prophet_r2, prophet_mape = calculate_metrics(
    prophet_actual,
    prophet_pred
)

# ============================================
# CALCULATE XGBOOST METRICS
# ============================================

xgb_mae, xgb_rmse, xgb_r2, xgb_mape = calculate_metrics(
    xgb_actual,
    xgb_pred
)

# ============================================
# CREATE COMPARISON TABLE
# ============================================

comparison_df = pd.DataFrame({

    'Model': [
        'Prophet',
        'XGBoost'
    ],

    'MAE': [
        prophet_mae,
        xgb_mae
    ],

    'RMSE': [
        prophet_rmse,
        xgb_rmse
    ],

    'R2_Score': [
        prophet_r2,
        xgb_r2
    ],

    'MAPE': [
        prophet_mape,
        xgb_mape
    ]

})

print("\nMODEL COMPARISON")
print(comparison_df)

# ============================================
# SAVE CSV
# ============================================

comparison_df.to_csv(
    "forecast_outputs/model_comparison.csv",
    index=False
)

# ============================================
# VISUAL COMPARISON GRAPH
# ============================================

plt.figure(figsize=(14, 7))

# Prophet
plt.plot(
    prophet_actual.values[:100],
    label='Actual Sales',
    linewidth=3
)

plt.plot(
    prophet_pred.values[:100],
    label='Prophet Prediction'
)

# XGBoost
plt.plot(
    xgb_pred.values[:100],
    label='XGBoost Prediction'
)

plt.title(
    "Forecast Model Comparison"
)

plt.xlabel("Samples")

plt.ylabel("Sales")

plt.legend()

plt.savefig(
    "forecast_outputs/model_comparison.png"
)

print(
    "\nMODEL COMPARISON COMPLETED SUCCESSFULLY"
)