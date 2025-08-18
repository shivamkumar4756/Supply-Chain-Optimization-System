import os
import logging
import pandas as pd
from prophet import Prophet
from sklearn.ensemble import IsolationForest
import joblib

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

# Paths
RAW_DATA_DIR = "data/raw"
PROCESSED_DATA_DIR = "data/processed"
MODELS_DIR = "models"

os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

def get_latest_csv(raw_dir):
    """Find the latest sales CSV in the raw folder."""
    csv_files = [f for f in os.listdir(raw_dir) if f.endswith(".csv")]
    if not csv_files:
        return None
    latest_file = max(csv_files, key=lambda f: os.path.getctime(os.path.join(raw_dir, f)))
    return os.path.join(raw_dir, latest_file)

def train_prophet(df):
    """Train Prophet model."""
    try:
        logging.info("Starting Prophet model training...")

        prophet_df = df.rename(columns={
            "timestamp": "ds",
            "sales_volume": "y"
        })[["ds", "y"]]

        prophet_df["ds"] = pd.to_datetime(prophet_df["ds"])

        model = Prophet()
        model.fit(prophet_df)

        joblib.dump(model, os.path.join(MODELS_DIR, "prophet_model.pkl"))
        logging.info("✅ Prophet model trained and saved.")
    except Exception as e:
        logging.error(f"An error occurred during Prophet model training: {e}")

def train_isolation_forest(df):
    """Train Isolation Forest for anomaly detection."""
    try:
        logging.info("Starting Isolation Forest model training...")

        iso_df = df[["product_id", "sales_volume"]]

        model = IsolationForest(contamination=0.05, random_state=42)
        model.fit(iso_df)

        joblib.dump(model, os.path.join(MODELS_DIR, "isolation_forest.pkl"))
        logging.info("✅ Isolation Forest model trained and saved.")
    except Exception as e:
        logging.error(f"An error occurred during Isolation Forest model training: {e}")

if __name__ == "__main__":
    latest_csv = get_latest_csv(RAW_DATA_DIR)

    if latest_csv is None:
        logging.error(f"No CSV files found in {RAW_DATA_DIR}. Exiting...")
    else:
        logging.info(f"✅ Using latest sales data file: {latest_csv}")

        df = pd.read_csv(latest_csv)

        # Train models
        train_prophet(df)
        train_isolation_forest(df)
