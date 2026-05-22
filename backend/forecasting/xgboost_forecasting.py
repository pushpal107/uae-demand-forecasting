import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from sklearn.preprocessing import LabelEncoder

from xgboost import XGBRegressor

import matplotlib
matplotlib.use('Agg')

import matplotlib.pyplot as plt

# ---------------------------------------------------
# LOAD DATASET
# ---------------------------------------------------

print("\nLOADING FEATURE ENGINEERED DATASET...\n")

df = pd.read_csv(
    "datasets/csv/ML_Feature_Engineered_Dataset.csv"
)

print(df.shape)

# ---------------------------------------------------
# REMOVE NULLS
# ---------------------------------------------------

df = df.fillna(0)

# ---------------------------------------------------
# ENCODING CATEGORICAL COLUMNS
# ---------------------------------------------------

print("\nENCODING CATEGORICAL FEATURES...\n")

categorical_cols = df.select_dtypes(
    include=['object']
).columns

label_encoders = {}

for col in categorical_cols:

    le = LabelEncoder()

    df[col] = le.fit_transform(
        df[col].astype(str)
    )

    label_encoders[col] = le

# ---------------------------------------------------
# FEATURE SELECTION
# ---------------------------------------------------

print("\nSELECTING FEATURES...\n")

target = 'Quantity_Sold'

drop_cols = [
    'Quantity_Sold'
]

X = df.drop(columns=drop_cols)

y = df[target]

print("\nFEATURE MATRIX SHAPE:\n")
print(X.shape)

print("\nTARGET SHAPE:\n")
print(y.shape)

# ---------------------------------------------------
# TRAIN TEST SPLIT
# ---------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTRAIN TEST SPLIT COMPLETED\n")

# ---------------------------------------------------
# MODEL TRAINING
# ---------------------------------------------------

print("\nTRAINING XGBOOST MODEL...\n")

model = XGBRegressor(
    n_estimators=200,
    learning_rate=0.05,
    max_depth=8,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42
)

model.fit(
    X_train,
    y_train
)

print("\nMODEL TRAINING COMPLETED\n")

# ---------------------------------------------------
# PREDICTIONS
# ---------------------------------------------------

print("\nGENERATING PREDICTIONS...\n")

predictions = model.predict(X_test)

# ---------------------------------------------------
# EVALUATION
# ---------------------------------------------------

mae = mean_absolute_error(
    y_test,
    predictions
)

mse = mean_squared_error(
    y_test,
    predictions
)

rmse = np.sqrt(mse)

r2 = r2_score(
    y_test,
    predictions
)

print("\nMODEL EVALUATION\n")

print(f"MAE  : {mae}")

print(f"MSE  : {mse}")

print(f"RMSE : {rmse}")

print(f"R2   : {r2}")

# ---------------------------------------------------
# FEATURE IMPORTANCE
# ---------------------------------------------------

print("\nGENERATING FEATURE IMPORTANCE...\n")

feature_importance = pd.DataFrame({
    'Feature': X.columns,
    'Importance': model.feature_importances_
})

feature_importance = feature_importance.sort_values(
    by='Importance',
    ascending=False
)

print(feature_importance.head(20))

# ---------------------------------------------------
# SAVE FEATURE IMPORTANCE
# ---------------------------------------------------

feature_importance.to_csv(
    "forecast_outputs/xgboost_feature_importance.csv",
    index=False
)

# ---------------------------------------------------
# PLOT FEATURE IMPORTANCE
# ---------------------------------------------------

top_features = feature_importance.head(15)

plt.figure(figsize=(12, 8))

plt.barh(
    top_features['Feature'],
    top_features['Importance']
)

plt.xlabel("Importance")

plt.ylabel("Feature")

plt.title("Top 15 Important Features")

plt.gca().invert_yaxis()

plt.tight_layout()

plt.savefig(
    "forecast_outputs/xgboost_feature_importance.png"
)

# ---------------------------------------------------
# SAVE PREDICTIONS
# ---------------------------------------------------

prediction_df = pd.DataFrame({
    'Actual': y_test,
    'Predicted': predictions
})

prediction_df.to_csv(
    "forecast_outputs/xgboost_predictions.csv",
    index=False
)

print("\nPREDICTIONS SAVED\n")

# ---------------------------------------------------
# ACTUAL VS PREDICTED PLOT
# ---------------------------------------------------

plt.figure(figsize=(10, 6))

plt.scatter(
    y_test,
    predictions,
    alpha=0.5
)

plt.xlabel("Actual Sales")

plt.ylabel("Predicted Sales")

plt.title("Actual vs Predicted Sales")

plt.savefig(
    "forecast_outputs/xgboost_actual_vs_predicted.png"
)

forecast_df = pd.DataFrame({
    'Actual_Sales': y_test,
    'Predicted_Sales': predictions
})

forecast_df.to_csv(
    "forecast_outputs/XGBoost_Forecast.csv",
    index=False
)

print("\nXGBoost Forecast Saved")

print("\nXGBOOST FORECASTING COMPLETED\n")