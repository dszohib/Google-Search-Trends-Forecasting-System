import pandas as pd
import numpy as np
import os

def generate_google_trends_data():
    os.makedirs("data", exist_ok=True)

    dates = pd.date_range(start="2020-01-01", end="2025-12-31", freq="W")

    np.random.seed(42)

    base = np.linspace(20, 80, len(dates))  # growth trend
    seasonal = 10 * np.sin(np.arange(len(dates)) * 2 * np.pi / 52)  # yearly seasonality
    noise = np.random.normal(0, 5, len(dates))

    trend_score = base + seasonal + noise
    trend_score = np.clip(trend_score, 0, 100)

    df = pd.DataFrame({
        "Date": dates,
        "Search_Term": "AI Tools",
        "Trend_Score": trend_score.round(2)
    })

    df.to_csv("data/google_trends.csv", index=False)
    print("✅ Dataset created: data/google_trends.csv")

if __name__ == "__main__":
    generate_google_trends_data()
