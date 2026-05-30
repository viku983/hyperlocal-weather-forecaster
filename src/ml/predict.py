import os
import pickle
import sqlite3
import pandas as pd
import numpy as np
import datetime

# Relative imports
import sys
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data"))
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from db import get_db_connection
from features import encode_cyclical_time, generate_base_features

MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "models")

def get_latest_observation():
    """Fetches the single most recent row from actual_observations."""
    conn = get_db_connection()
    df = pd.read_sql_query("SELECT * FROM actual_observations ORDER BY timestamp DESC LIMIT 1", conn)
    conn.close()
    return df

def get_latest_raw_forecast():
    """Fetches the latest forecast batch issued from forecast_records."""
    conn = get_db_connection()
    # Find the latest forecast_time
    latest_time_df = pd.read_sql_query("SELECT forecast_time FROM forecast_records ORDER BY forecast_time DESC LIMIT 1", conn)
    if latest_time_df.empty:
        conn.close()
        return pd.DataFrame()
        
    latest_time = latest_time_df.iloc[0]["forecast_time"]
    df = pd.read_sql_query("SELECT * FROM forecast_records WHERE forecast_time = ?", conn, params=(latest_time,))
    conn.close()
    return df

def get_recent_observations_for_lags(n_hours=48):
    """Fetches the last N hours of actual observations to build lag/rolling features."""
    conn = get_db_connection()
    # Filter for hour-aligned records (minute == '00') to match training lag spaces
    df = pd.read_sql_query(
        f"SELECT * FROM actual_observations WHERE strftime('%M', timestamp) = '00' ORDER BY timestamp DESC LIMIT {n_hours}", 
        conn
    )
    conn.close()
    
    if df.empty:
        return pd.DataFrame()
        
    # Reverse to chronological order
    df = df.iloc[::-1].reset_index(drop=True)
    return df

def run_hyperlocal_bias_correction(raw_fcst_df):
    """
    Applies the trained bias correctors (MOS) to raw Open-Meteo forecasts.
    """
    if raw_fcst_df.empty:
        return raw_fcst_df
        
    bias_correctors_path = os.path.join(MODELS_DIR, "bias_correctors.pkl")
    if not os.path.exists(bias_correctors_path):
        # If no models exist, return unmodified
        print("Warning: bias_correctors.pkl not found. Returning raw forecasts.")
        for col in ["temperature", "humidity", "wind_speed", "wind_direction"]:
            raw_fcst_df[f"{col}_corrected"] = raw_fcst_df[col]
        return raw_fcst_df
        
    with open(bias_correctors_path, "rb") as f:
        bias_models = pickle.load(f)
        
    df = raw_fcst_df.copy()
    # Add cyclical time for the target forecast times
    df = encode_cyclical_time(df, time_col="target_time")
    
    # We also need features like temperature_fc, humidity_fc, etc. for XGB bias corrector
    # Let's map target names to the names we used in training feature columns
    name_mapping = {
        "temperature": "temperature",
        "humidity": "humidity",
        "wind_speed": "wind_speed",
        "wind_direction": "wind_direction"
    }
    
    for key, model_info in bias_models.items():
        if key not in df.columns:
            continue
            
        corrected_col = f"{key}_corrected"
        
        if model_info["type"] == "identity":
            df[corrected_col] = df[key]
        elif model_info["type"] == "offset":
            offset = model_info["offset"]
            df[corrected_col] = df[key] + offset
            # Clip bounds
            if key == "humidity":
                df[corrected_col] = df[corrected_col].clip(0, 100)
            elif key in ["temperature", "wind_speed"]:
                df[corrected_col] = df[corrected_col].clip(lower=0)
        elif model_info["type"] == "linear":
            reg_model = model_info["model"]
            feat_cols = model_info["features"]
            
            # Prepare df with the names expected by the model (e.g. temperature_fc, etc.)
            pred_inputs = df.copy()
            for k in name_mapping.keys():
                pred_inputs[f"{k}_fc"] = pred_inputs[k]
                
            X_pred = pred_inputs[feat_cols]
            preds = reg_model.predict(X_pred)
            df[corrected_col] = preds
            
            # Clip bounds
            if key == "humidity":
                df[corrected_col] = df[corrected_col].clip(0, 100)
            elif key in ["temperature", "wind_speed"]:
                df[corrected_col] = df[corrected_col].clip(lower=0)
        elif model_info["type"] == "xgb":
            # Reconstruct feature dataframe
            xgb_model = model_info["model"]
            feat_cols = model_info["features"]
            
            # Prepare df with the names expected by XGB (e.g. temperature_fc, etc.)
            pred_inputs = df.copy()
            for k in name_mapping.keys():
                pred_inputs[f"{k}_fc"] = pred_inputs[k]
                
            X_pred = pred_inputs[feat_cols]
            
            # Predict
            preds = xgb_model.predict(X_pred)
            df[corrected_col] = preds
            
            # Clip bounds
            if key == "humidity":
                df[corrected_col] = df[corrected_col].clip(0, 100)
            elif key in ["temperature", "wind_speed"]:
                df[corrected_col] = df[corrected_col].clip(lower=0)
                
    return df

def run_base_ml_predictions():
    """
    Applies the base ML models to the latest actual observations.
    Predicts for horizons +6h, +12h, +24h.
    """
    obs_df = get_recent_observations_for_lags(48)
    if len(obs_df) < 25:
        print("Warning: Insufficient observations to compute lags for base ML forecasting.")
        return {}
        
    # Align schema with historical_weather for feature generator
    # historical_weather schema: timestamp, temperature, humidity, precipitation, wind_speed, wind_direction, cloud_cover
    # actual_observations: timestamp, temperature, humidity, precipitation_intensity, precipitation_accumulation, wind_speed, wind_direction
    input_df = obs_df.copy()
    input_df["precipitation"] = input_df["precipitation_accumulation"].fillna(0.0)
    input_df["cloud_cover"] = 0.0 # WeatherUnion doesn't have it, set placeholder
    
    # Generate lag/rolling features
    feat_df = generate_base_features(input_df)
    latest_row = feat_df.iloc[[-1]] # Take the last row (current time)
    
    horizons = list(range(1, 25))
    targets = ["temperature", "humidity", "precipitation", "wind_speed", "wind_direction"]
    
    predictions = {}
    
    for horizon in horizons:
        predictions[horizon] = {}
        for target in targets:
            model_key = f"base_{target}_{horizon}h"
            
            if target == "precipitation":
                # Probability
                prob_path = os.path.join(MODELS_DIR, f"{model_key}_prob.pkl")
                if os.path.exists(prob_path):
                    with open(prob_path, "rb") as f:
                        clf, feat_cols = pickle.load(f)
                    prob_pred = clf.predict_proba(latest_row[feat_cols])[0][1]
                    predictions[horizon]["precipitation_probability"] = float(prob_pred * 100) # Percentage
                else:
                    predictions[horizon]["precipitation_probability"] = 0.0
                    
                # Amount
                amt_path = os.path.join(MODELS_DIR, f"{model_key}_amount.pkl")
                if os.path.exists(amt_path):
                    with open(amt_path, "rb") as f:
                        reg, feat_cols = pickle.load(f)
                    amt_pred = reg.predict(latest_row[feat_cols])[0]
                    predictions[horizon]["precipitation"] = max(0.0, float(amt_pred))
                else:
                    predictions[horizon]["precipitation"] = 0.0
            else:
                path = os.path.join(MODELS_DIR, f"{model_key}.pkl")
                if os.path.exists(path):
                    with open(path, "rb") as f:
                        model, feat_cols = pickle.load(f)
                    pred = model.predict(latest_row[feat_cols])[0]
                    
                    # Clip
                    if target == "humidity":
                        pred = np.clip(pred, 0, 100)
                    elif target in ["temperature", "wind_speed"]:
                        pred = max(0.0, pred)
                        
                    predictions[horizon][target] = float(pred)
                else:
                    predictions[horizon][target] = None
                    
    return predictions

if __name__ == "__main__":
    # Test predict
    fcst = get_latest_raw_forecast()
    if not fcst.empty:
        corrected = run_hyperlocal_bias_correction(fcst)
        print("Raw vs Corrected Temp:")
        print(corrected[["target_time", "temperature", "temperature_corrected"]].head())
    else:
        print("No forecasts in DB.")
