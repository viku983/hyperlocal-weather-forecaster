import pandas as pd
import numpy as np

def encode_cyclical_time(df, time_col="timestamp"):
    """
    Encodes hour and day-of-year cyclically using sine and cosine.
    """
    df = df.copy()
    timestamps = pd.to_datetime(df[time_col])
    
    df["hour"] = timestamps.dt.hour
    df["day_of_year"] = timestamps.dt.dayofyear
    
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24.0)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24.0)
    
    df["doy_sin"] = np.sin(2 * np.pi * df["day_of_year"] / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * df["day_of_year"] / 365.25)
    
    return df

def generate_base_features(df, lag_hours=[1, 2, 3, 24], rolling_windows=[6, 12, 24]):
    """
    Generates lag and rolling features for the base model.
    Assumes df is sorted by timestamp and has no gaps.
    """
    df = df.copy()
    df = df.sort_values("timestamp").reset_index(drop=True)
    
    feature_cols = ["temperature", "humidity", "precipitation", "wind_speed", "wind_direction", "cloud_cover"]
    
    # Check if we have enough data
    if df.empty:
        return df
        
    # Cyclical encoding
    df = encode_cyclical_time(df)
    
    new_features = {}
    
    # Lag features
    for col in feature_cols:
        if col in df.columns:
            for lag in lag_hours:
                new_features[f"{col}_lag_{lag}"] = df[col].shift(lag)
                
    # Rolling features
    for col in ["temperature", "humidity", "wind_speed"]:
        if col in df.columns:
            for window in rolling_windows:
                new_features[f"{col}_roll_mean_{window}"] = df[col].rolling(window=window, min_periods=1).mean()
                new_features[f"{col}_roll_std_{window}"] = df[col].rolling(window=window, min_periods=1).std().fillna(0)
                
    new_df = pd.concat([df, pd.DataFrame(new_features)], axis=1)
    
    return new_df

def create_training_dataset(df, target_horizon_hours=6):
    """
    Creates target variables for a specific horizon.
    """
    df = df.copy()
    # Sort just in case
    df = df.sort_values("timestamp").reset_index(drop=True)
    
    targets = {
        "target_temperature": df["temperature"].shift(-target_horizon_hours),
        "target_humidity": df["humidity"].shift(-target_horizon_hours),
        "target_precipitation": df["precipitation"].shift(-target_horizon_hours),
        "target_wind_speed": df["wind_speed"].shift(-target_horizon_hours),
        "target_wind_direction": df["wind_direction"].shift(-target_horizon_hours),
        "target_cloud_cover": df["cloud_cover"].shift(-target_horizon_hours)
    }
    
    target_df = pd.DataFrame(targets)
    # Binary target for rain probability
    target_df["target_precip_prob"] = (target_df["target_precipitation"] > 0.1).astype(int)
    
    dataset = pd.concat([df, target_df], axis=1)
    
    # Drop rows where targets are NaN (the last rows in the dataframe)
    dataset = dataset.dropna(subset=list(targets.keys()))
    # Drop initial rows that have NaN lag features
    lag_cols = [c for c in dataset.columns if "_lag_" in c]
    dataset = dataset.dropna(subset=lag_cols)
    
    return dataset

def create_bias_dataset(forecast_df, actual_df):
    """
    Aligns forecast records with actual ground truth observations for bias correction.
    forecast_df: containing target_time, temperature, humidity, precipitation, wind_speed, wind_direction, cloud_cover, etc.
    actual_df: containing timestamp, temperature, humidity, precipitation_accumulation, wind_speed, wind_direction
    """
    # Standardize time columns for join
    fc = forecast_df.copy()
    act = actual_df.copy()
    
    fc["target_time"] = pd.to_datetime(fc["target_time"])
    act["timestamp"] = pd.to_datetime(act["timestamp"])
    
    # Merge on target_time = timestamp
    merged = pd.merge(fc, act, left_on="target_time", right_on="timestamp", suffixes=("_fc", "_act"))
    
    # Add cyclical time
    merged = encode_cyclical_time(merged, time_col="target_time")
    
    # Let's extract targets and inputs
    # Target: observed actual parameter
    # Input: forecasted parameter, error/bias, time elements
    
    return merged
