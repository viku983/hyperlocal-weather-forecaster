import os
import sqlite3
import pickle
import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, accuracy_score

# Relative imports from src/data and src/ml
import sys
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data"))
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from db import get_db_connection
from features import generate_base_features, create_training_dataset, create_bias_dataset

MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "models")
os.makedirs(MODELS_DIR, exist_ok=True)

def train_base_forecasters():
    """
    Trains base forecasting models on historical Open-Meteo data
    to predict parameters at 6h, 12h, and 24h horizons.
    """
    print("\n--- Training Base Forecasting Models ---")
    conn = get_db_connection()
    df = pd.read_sql_query("SELECT * FROM historical_weather ORDER BY timestamp ASC", conn)
    conn.close()
    
    if len(df) < 100:
        print(f"Error: Not enough historical records in database ({len(df)} rows). Run bootstrap first.")
        return False
        
    print(f"Loaded {len(df)} historical records from database.")
    
    # Generate lag/rolling features
    df_features = generate_base_features(df)
    
    # Exclude metadata and target columns from features list
    exclude_cols = ["timestamp", "hour", "day_of_year"]
    
    horizons = list(range(1, 25))
    targets = ["temperature", "humidity", "precipitation", "wind_speed", "wind_direction", "cloud_cover"]
    
    for horizon in horizons:
        print(f"\nTraining for Horizon: +{horizon} Hours...")
        dataset = create_training_dataset(df_features, target_horizon_hours=horizon)
        
        # Define features
        feature_cols = [c for c in dataset.columns if c not in exclude_cols and not c.startswith("target_")]
        
        X = dataset[feature_cols]
        
        # Split train/test
        X_train, X_test = train_test_split(X, test_size=0.2, shuffle=False) # Sequential split for time-series
        
        for target in targets:
            model_key = f"base_{target}_{horizon}h"
            
            if target == "precipitation":
                # For precipitation, we do two things:
                # 1. Classify if it will rain: target_precip_prob
                # 2. Regress the amount if it rains: target_precipitation
                
                # 1. Rain Probability
                y_prob = dataset["target_precip_prob"]
                y_train_prob, y_test_prob = train_test_split(y_prob, test_size=0.2, shuffle=False)
                
                clf = xgb.XGBClassifier(n_estimators=100, max_depth=5, learning_rate=0.05, random_state=42)
                clf.fit(X_train, y_train_prob)
                
                # Eval
                preds_prob = clf.predict(X_test)
                acc = accuracy_score(y_test_prob, preds_prob)
                print(f"  {model_key}_prob: Acc = {acc:.3f}")
                
                # Save
                with open(os.path.join(MODELS_DIR, f"{model_key}_prob.pkl"), "wb") as f:
                    pickle.dump((clf, feature_cols), f)
                
                # 2. Rain Amount
                y_reg = dataset["target_precipitation"]
                y_train_reg, y_test_reg = train_test_split(y_reg, test_size=0.2, shuffle=False)
                
                reg = xgb.XGBRegressor(n_estimators=100, max_depth=5, learning_rate=0.05, random_state=42)
                reg.fit(X_train, y_train_reg)
                
                # Eval
                preds_reg = reg.predict(X_test)
                mae = mean_absolute_error(y_test_reg, preds_reg)
                print(f"  {model_key}_amount: MAE = {mae:.3f} mm")
                
                # Save
                with open(os.path.join(MODELS_DIR, f"{model_key}_amount.pkl"), "wb") as f:
                    pickle.dump((reg, feature_cols), f)
            else:
                y = dataset[f"target_{target}"]
                y_train, y_test = train_test_split(y, test_size=0.2, shuffle=False)
                
                reg = xgb.XGBRegressor(n_estimators=100, max_depth=5, learning_rate=0.05, random_state=42)
                reg.fit(X_train, y_train)
                
                # Eval
                preds = reg.predict(X_test)
                mae = mean_absolute_error(y_test, preds)
                rmse = np.sqrt(mean_squared_error(y_test, preds))
                print(f"  {model_key}: MAE = {mae:.3f}, RMSE = {rmse:.3f}")
                
                # Save
                with open(os.path.join(MODELS_DIR, f"{model_key}.pkl"), "wb") as f:
                    pickle.dump((reg, feature_cols), f)
                    
    print("Base models training completed and saved to /models")
    return True

def train_bias_correctors():
    """
    Trains bias correction models (MOS) comparing raw Open-Meteo forecasts
    against WeatherUnion live actuals.
    If insufficient data exists, builds a fallback rolling offset model.
    """
    print("\n--- Training Bias Correction Models (MOS) ---")
    conn = get_db_connection()
    
    forecasts_df = pd.read_sql_query("SELECT * FROM forecast_records", conn)
    actuals_df = pd.read_sql_query("SELECT * FROM actual_observations", conn)
    conn.close()
    
    bias_models = {}
    targets = ["temperature", "humidity", "wind_speed", "wind_direction"]
    
    # We need a minimum number of aligned records for ML.
    # If not enough, we fallback to a simple historical mean error (bias offset)
    min_ml_records = 10
    
    if len(forecasts_df) == 0 or len(actuals_df) == 0:
        print("No paired forecast/actual data available yet. Using identity mapping (bias = 0) as fallback.")
        for target in targets:
            bias_models[target] = {"type": "identity", "offset": 0.0}
    else:
        merged = create_bias_dataset(forecasts_df, actuals_df)
        print(f"Found {len(merged)} aligned forecast-observation pairs.")
        
        if len(merged) < min_ml_records:
            print(f"Insufficient aligned data ({len(merged)} < {min_ml_records}) for ML bias correction.")
            print("Calculating rolling bias offsets as fallback...")
            
            for target in targets:
                # Calculate bias: Actual - Forecast
                forecast_col = f"{target}_fc"
                actual_col = f"{target}_act"
                
                if forecast_col in merged.columns and actual_col in merged.columns:
                    diffs = merged[actual_col] - merged[forecast_col]
                    mean_bias = float(diffs.mean()) if not diffs.isnull().all() else 0.0
                    print(f"  {target} average bias: {mean_bias:+.3f} (Local vs Public)")
                    bias_models[target] = {
                        "type": "offset",
                        "offset": mean_bias
                    }
                else:
                    bias_models[target] = {"type": "identity", "offset": 0.0}
        else:
            print("Training XGBoost Bias Correction models...")
            # We have enough data to train an ML bias corrector
            for target in targets:
                forecast_col = f"{target}_fc"
                actual_col = f"{target}_act"
                
                # Features: forecasted value, time of day/year, and other forecast parameters
                features_cols = [
                    f"{target}_fc", "hour_sin", "hour_cos", "doy_sin", "doy_cos",
                    "temperature_fc", "humidity_fc", "wind_speed_fc"
                ]
                # Deduplicate column names to prevent duplicate-indexing bugs (returning a DataFrame instead of a Series)
                features_cols = list(dict.fromkeys(features_cols))
                
                # Clean NaNs
                clean_df = merged.dropna(subset=[actual_col] + features_cols)
                
                if len(clean_df) >= min_ml_records:
                    X = clean_df[features_cols]
                    y = clean_df[actual_col]
                    
                    # If we have very few observations (< 500), XGBoost will overfit to the daytime hours
                    # and predict flat lines for the night hours due to lack of night-time training data.
                    # A Linear Regression model naturally extrapolates the trend to night-time.
                    if len(clean_df) < 500:
                        from sklearn.linear_model import LinearRegression
                        single_feat = [f"{target}_fc"]
                        reg = LinearRegression()
                        reg.fit(clean_df[single_feat], y)
                        
                        bias_models[target] = {
                            "type": "linear",
                            "model": reg,
                            "features": single_feat
                        }
                        print(f"  Trained Linear Regression bias corrector for {target} (coef={reg.coef_[0]:.3f}, intercept={reg.intercept_:.3f}).")
                    else:
                        # Prevent overfitting once dataset is moderate but still use XGBoost
                        n_est = 50
                        depth = 3
                        lr = 0.1
                        
                        reg = xgb.XGBRegressor(
                            n_estimators=n_est, 
                            max_depth=depth, 
                            learning_rate=lr, 
                            reg_alpha=1.0, 
                            reg_lambda=1.0, 
                            random_state=42
                        )
                        reg.fit(X, y)
                        
                        # Save model details
                        bias_models[target] = {
                            "type": "xgb",
                            "model": reg,
                            "features": features_cols
                        }
                        print(f"  Trained XGB bias corrector for {target} (n_est={n_est}, depth={depth}).")
                else:
                    # Fallback to offset
                    diffs = merged[actual_col] - merged[forecast_col]
                    mean_bias = float(diffs.mean()) if not diffs.isnull().all() else 0.0
                    bias_models[target] = {
                        "type": "offset",
                        "offset": mean_bias
                    }
                    print(f"  Fallback offset for {target} due to missing columns or insufficient non-nulls.")
                    
    # Save the bias models dict
    with open(os.path.join(MODELS_DIR, "bias_correctors.pkl"), "wb") as f:
        pickle.dump(bias_models, f)
    print("Bias correctors saved to /models/bias_correctors.pkl")
    return True

if __name__ == "__main__":
    # Test run
    train_base_forecasters()
    train_bias_correctors()
