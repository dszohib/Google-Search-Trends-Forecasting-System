import pandas as pd
import numpy as np
import os
import joblib

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

def create_features(df):
    df = df.copy()
    df["Lag_1"] = df["Trend_Score"].shift(1)
    df["Lag_2"] = df["Trend_Score"].shift(2)
    df["Lag_3"] = df["Trend_Score"].shift(3)

    df["Rolling_Mean_4"] = df["Trend_Score"].rolling(window=4).mean()
    df["Rolling_Mean_8"] = df["Trend_Score"].rolling(window=8).mean()

    df["WeekOfYear"] = df["Date"].dt.isocalendar().week.astype(int)
    df["Month"] = df["Date"].dt.month
    df["Year"] = df["Date"].dt.year

    df.dropna(inplace=True)
    return df

def train_trends_model(data_path="outputs/cleaned_trends.csv"):
    df = pd.read_csv(data_path)
    df["Date"] = pd.to_datetime(df["Date"])

    df = create_features(df)

    X = df.drop(columns=["Trend_Score", "Date", "Search_Term"])
    y = df["Trend_Score"]

    split_index = int(len(df) * 0.8)
    X_train, X_test = X.iloc[:split_index], X.iloc[split_index:]
    y_train, y_test = y.iloc[:split_index], y.iloc[split_index:]

    model = RandomForestRegressor(n_estimators=200, random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    rmse = mean_squared_error(y_test, y_pred) ** 0.5

    os.makedirs("models", exist_ok=True)
    joblib.dump(model, "models/trends_model.pkl")

    print("✅ Model trained successfully!")
    print(f"MAE = {mae}")
    print(f"RMSE = {rmse}")

    return model

if __name__ == "__main__":
    train_trends_model()
