import sys
import os
import datetime
import pandas as pd

# Add src directories dynamically to path
tests_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(tests_dir)
sys.path.append(os.path.join(project_root, "src"))
sys.path.append(os.path.join(project_root, "src", "data"))
sys.path.append(os.path.join(project_root, "src", "ml"))

from db import get_db_connection
from predict import run_hyperlocal_bias_correction

def check_data():
    hours_past = 12
    hours_future = 12
    current_time = datetime.datetime.now()
    start_time = current_time - datetime.timedelta(hours=hours_past)
    end_time = current_time + datetime.timedelta(hours=hours_future)
    
    conn = get_db_connection()
    obs_query = """
        SELECT timestamp, temperature, humidity, wind_speed 
        FROM actual_observations 
        WHERE datetime(timestamp) >= datetime(?) AND datetime(timestamp) <= datetime(?)
        ORDER BY timestamp ASC
    """
    obs_df = pd.read_sql_query(obs_query, conn, params=(start_time.strftime("%Y-%m-%d %H:%M:%S"), current_time.strftime("%Y-%m-%d %H:%M:%S")))
    
    fc_query = """
        SELECT target_time, forecast_time, temperature, humidity, wind_speed, wind_direction, cloud_cover
        FROM forecast_records
        WHERE datetime(target_time) >= datetime(?) AND datetime(target_time) <= datetime(?)
    """
    raw_fcst_df = pd.read_sql_query(fc_query, conn, params=(start_time.strftime("%Y-%m-%d %H:%M:%S"), end_time.strftime("%Y-%m-%d %H:%M:%S")))
    conn.close()
    
    print(f"raw_fcst_df shape: {raw_fcst_df.shape}")
    print(f"obs_df shape: {obs_df.shape}")
    
    if not raw_fcst_df.empty:
        raw_fcst_df["forecast_time"] = pd.to_datetime(raw_fcst_df["forecast_time"])
        raw_fcst_df = raw_fcst_df.sort_values("forecast_time").groupby("target_time").last().reset_index()
        print(f"Deduplicated raw_fcst_df shape: {raw_fcst_df.shape}")
        
        fcst_df = run_hyperlocal_bias_correction(raw_fcst_df)
        print(f"Bias corrected fcst_df shape: {fcst_df.shape}")
        print("Bias corrected columns:", list(fcst_df.columns))
        
        fcst_df["time_parsed"] = pd.to_datetime(fcst_df["target_time"])
        fcst_df = fcst_df.sort_values("time_parsed")
        
        if len(fcst_df) > 1:
            fcst_df = fcst_df.set_index("time_parsed")
            cols_to_keep = [
                "temperature", "temperature_corrected", 
                "humidity", "humidity_corrected", 
                "wind_speed", "wind_speed_corrected", 
                "cloud_cover"
            ]
            cols_to_keep = [c for c in cols_to_keep if c in fcst_df.columns]
            
            fcst_df = fcst_df[cols_to_keep].resample("30min").interpolate(method="linear").reset_index()
            print("After resampling:")
            print(fcst_df.dtypes)
            print("Null counts after resampling:")
            print(fcst_df.isnull().sum())
            print("First 3 rows:")
            print(fcst_df.head(3))
        else:
            print("fcst_df length <= 1, no resampling performed")

if __name__ == "__main__":
    check_data()
