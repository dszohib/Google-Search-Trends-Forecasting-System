import pandas as pd
import os

def preprocess_trends(input_path="data/google_trends.csv", output_path="outputs/cleaned_trends.csv"):
    os.makedirs("outputs", exist_ok=True)

    df = pd.read_csv(input_path)
    df["Date"] = pd.to_datetime(df["Date"])

    df = df.sort_values("Date")

    df.to_csv(output_path, index=False)
    print(f"✅ Cleaned dataset saved: {output_path}")

    return df

if __name__ == "__main__":
    preprocess_trends()
