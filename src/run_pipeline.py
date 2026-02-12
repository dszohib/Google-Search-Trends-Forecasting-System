from generate_data import generate_google_trends_data
from preprocess import preprocess_trends
from train_model import train_trends_model
from forecast import forecast_future

def run_pipeline():
    print("🚀 Running Google Search Trends Forecasting Pipeline...")

    generate_google_trends_data()
    preprocess_trends()
    train_trends_model()
    forecast_future(weeks=12)

    print("✅ Pipeline completed successfully!")

if __name__ == "__main__":
    run_pipeline()
