import pandas as pd
import numpy as np
import joblib
import os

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

    return df

def forecast_future(weeks=12):
    df = pd.read_csv("outputs/cleaned_trends.csv")
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date")

    model = joblib.load("models/trends_model.pkl")

    future_rows = []

    for i in range(weeks):
        df_feat = create_features(df).dropna()

        last_row = df_feat.iloc[-1]
        X_last = last_row.drop(["Trend_Score", "Date", "Search_Term"]).values.reshape(1, -1)

        pred = model.predict(X_last)[0]

        next_date = df["Date"].max() + pd.Timedelta(weeks=1)

        new_row = {
            "Date": next_date,
            "Search_Term": "AI Tools",
            "Trend_Score": pred
        }

        df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)

        future_rows.append(new_row)

    forecast_df = pd.DataFrame(future_rows)

    os.makedirs("outputs", exist_ok=True)
    forecast_df.to_csv("outputs/forecast_results.csv", index=False)

    print("✅ Forecast saved: outputs/forecast_results.csv")

    return forecast_df

if __name__ == "__main__":
    forecast_future()
