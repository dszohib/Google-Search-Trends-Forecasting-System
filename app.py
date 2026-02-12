import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

st.set_page_config(page_title="Google Trends Forecast Dashboard", layout="wide")

st.title("📈 Google Search Trends Forecasting Dashboard")
st.write("This dashboard forecasts future Google Search Trend scores using Time Series ML.")

st.sidebar.header("Forecast Settings")
weeks = st.sidebar.slider("Forecast Weeks", 4, 52, 12)

st.subheader("📌 Historical Trend Data")

try:
    df = pd.read_csv("outputs/cleaned_trends.csv")
    df["Date"] = pd.to_datetime(df["Date"])
    st.dataframe(df.tail(30), use_container_width=True)

    st.subheader("📊 Trend Graph (Historical)")

    fig = plt.figure()
    plt.plot(df["Date"], df["Trend_Score"])
    plt.xlabel("Date")
    plt.ylabel("Trend Score")
    plt.title("Google Search Trend Score Over Time")
    st.pyplot(fig)

except:
    st.warning("⚠️ Run pipeline first to generate dataset.")

st.subheader("🔮 Forecast Results")

try:
    forecast_df = pd.read_csv("outputs/forecast_results.csv")
    forecast_df["Date"] = pd.to_datetime(forecast_df["Date"])
    st.dataframe(forecast_df, use_container_width=True)

    st.subheader("📊 Forecast Graph")

    combined = pd.concat([df, forecast_df], ignore_index=True)

    fig2 = plt.figure()
    plt.plot(combined["Date"], combined["Trend_Score"])
    plt.xlabel("Date")
    plt.ylabel("Trend Score")
    plt.title("Google Search Trends Forecast (Historical + Future)")
    st.pyplot(fig2)

except:
    st.warning("⚠️ Forecast file not found. Run pipeline first.")
