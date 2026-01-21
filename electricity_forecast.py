import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt


# -----------------------------
# 1. Load Dataset
# -----------------------------
df = pd.read_csv("electricity_usage.csv")

df['date'] = pd.to_datetime(df['date'])
df = df.sort_values('date').reset_index(drop=True)

# -----------------------------
# 2. Feature Engineering
# -----------------------------
# Lag features
df['lag_1'] = df['consumption'].shift(1)
df['lag_7'] = df['consumption'].shift(7)

# Rolling averages
df['rolling_7'] = df['consumption'].rolling(window=7).mean()
df['rolling_14'] = df['consumption'].rolling(window=14).mean()

# Drop missing rows
df.dropna(inplace=True)

# -----------------------------
# 3. Train-Test Split
# -----------------------------
X = df[['lag_1', 'lag_7', 'rolling_7', 'rolling_14']]
y = df['consumption']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, shuffle=False
)

# -----------------------------
# 4. Train Model
# -----------------------------
model = LinearRegression()
model.fit(X_train, y_train)

# -----------------------------
# 5. Evaluation
# -----------------------------
y_pred = model.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)

print(f"Mean Absolute Error (MAE): {mae:.3f}")

plt.figure()
plt.plot(y_test.values, label="Actual Consumption")
plt.plot(y_pred, label="Predicted Consumption")
plt.title("Actual vs Predicted Electricity Consumption (Test Set)")
plt.xlabel("Time Index")
plt.ylabel("Consumption")
plt.legend()
plt.show()


residuals = y_test.values - y_pred

plt.figure()
plt.plot(residuals)
plt.title("Residual Errors (Actual − Predicted)")
plt.xlabel("Time Index")
plt.ylabel("Error")
plt.axhline(0)
plt.show()


# -----------------------------
# 6. Forecast Next 7 Days
# -----------------------------
last_known = df.copy()

future_predictions = []

for i in range(7):
    lag_1 = last_known.iloc[-1]['consumption']
    lag_7 = last_known.iloc[-7]['consumption']
    rolling_7 = last_known['consumption'].tail(7).mean()
    rolling_14 = last_known['consumption'].tail(14).mean()

    X_future = pd.DataFrame(
    [[lag_1, lag_7, rolling_7, rolling_14]],
    columns=['lag_1', 'lag_7', 'rolling_7', 'rolling_14']
)

    prediction = model.predict(X_future)[0]

    future_predictions.append(prediction)

    new_row = {
        'date': last_known.iloc[-1]['date'] + pd.Timedelta(days=1),
        'consumption': prediction
    }

    last_known = pd.concat(
        [last_known, pd.DataFrame([new_row])],
        ignore_index=True
    )


# -----------------------------
# 7. Save Forecast
# -----------------------------
forecast_df = pd.DataFrame({
    'date': pd.date_range(
        start=df.iloc[-1]['date'] + pd.Timedelta(days=1),
        periods=7
    ),
    'predicted_consumption': future_predictions
})

forecast_df.to_csv("forecast_next_7_days.csv", index=False)

print("\nForecast saved as 'forecast_next_7_days.csv'")
print(forecast_df)

plt.figure()

# Plot last 30 days of actual data
plt.plot(
    df['date'].tail(30),
    df['consumption'].tail(30),
    label="Historical Consumption"
)

# Plot forecast
plt.plot(
    forecast_df['date'],
    forecast_df['predicted_consumption'],
    label="7-Day Forecast"
)

plt.title("Electricity Consumption Forecast")
plt.xlabel("Date")
plt.ylabel("Consumption")
plt.legend()
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

