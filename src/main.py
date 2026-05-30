import argparse
import sys
import os
import subprocess
from dotenv import load_dotenv

# Load env variables
load_dotenv(dotenv_path=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env"))


# Add src directories to path
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"))
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "ml"))

from db import init_db
from historical_loader import bootstrap_historical_data
from ingest_weather import ingest_now
from train import train_bias_correctors

def main():
    parser = argparse.ArgumentParser(description="Hyperlocal Weather Forecasting Engine Command Line Interface")
    
    parser.add_argument("--bootstrap", action="store_true", help="Bootstrap historical weather data from Open-Meteo Archive")
    parser.add_argument("--start-date", type=str, default="2025-01-01", help="Start date for bootstrapping (YYYY-MM-DD)")
    parser.add_argument("--end-date", type=str, help="End date for bootstrapping (YYYY-MM-DD)")
    
    parser.add_argument("--ingest", action="store_true", help="Run the hourly weather ingestion task (WeatherUnion + Open-Meteo)")
    parser.add_argument("--train", action="store_true", help="Train the forecasting and bias correction ML models")
    
    parser.add_argument("--ui", action="store_true", help="Launch the local Streamlit dashboard")
    
    args = parser.parse_args()
    
    # Initialize DB by default
    init_db()
    
    # Check flags
    if not (args.bootstrap or args.ingest or args.train or args.ui):
        parser.print_help()
        return
        
    if args.bootstrap:
        lat = float(os.getenv("LATITUDE", "18.6117"))
        lon = float(os.getenv("LONGITUDE", "73.7143"))
        bootstrap_historical_data(lat, lon, start_date=args.start_date, end_date=args.end_date)
        
    if args.ingest:
        print("Running hourly weather ingestion...")
        ingest_now()
        
    if args.train:
        print("Starting machine learning training pipeline...")
        bias_success = train_bias_correctors()
        if bias_success:
            print("Bias correction models trained and saved successfully!")
        else:
            print("Model training failed.")
            
    if args.ui:
        print("Launching Streamlit UI...")
        app_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "app.py")
        subprocess.run(["streamlit", "run", app_path])

if __name__ == "__main__":
    main()
