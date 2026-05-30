import sys
import os
import unittest
import pandas as pd
import numpy as np

# Add src directories to path
sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "data"))
sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "ml"))

from db import init_db, get_db_connection
from ingest_weather import fetch_weather_union_current
from features import encode_cyclical_time, generate_base_features

class TestPipeline(unittest.TestCase):
    
    def setUp(self):
        # We can run database init to check it works
        init_db()
        
    def test_database_init(self):
        conn = get_db_connection()
        cursor = conn.cursor()
        
        # Check tables exist
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table'")
        tables = [row[0] for row in cursor.fetchall()]
        
        self.assertIn("historical_weather", tables)
        self.assertIn("forecast_records", tables)
        self.assertIn("actual_observations", tables)
        conn.close()

    def test_cyclical_time_encoding(self):
        df = pd.DataFrame({
            "timestamp": ["2026-05-27 12:00:00", "2026-05-27 00:00:00"]
        })
        encoded = encode_cyclical_time(df)
        
        # Check that sine/cosine columns exist
        self.assertIn("hour_sin", encoded.columns)
        self.assertIn("hour_cos", encoded.columns)
        self.assertIn("doy_sin", encoded.columns)
        self.assertIn("doy_cos", encoded.columns)
        
        # At 12:00 (midday), hour_sin should be close to 0 (sin(pi) = 0)
        # At 00:00 (midnight), hour_sin should be 0 (sin(0) = 0)
        self.assertAlmostEqual(encoded.iloc[0]["hour_sin"], 0.0, places=4)
        self.assertAlmostEqual(encoded.iloc[1]["hour_sin"], 0.0, places=4)
        
        # At 00:00, hour_cos should be 1.0 (cos(0) = 1)
        self.assertAlmostEqual(encoded.iloc[1]["hour_cos"], 1.0, places=4)

    def test_feature_generation(self):
        # Build 30 hours of continuous data to satisfy lag & rolling requirements
        timestamps = pd.date_range(start="2026-05-01 00:00:00", periods=30, freq="h").strftime("%Y-%m-%d %H:%M:%S")
        df = pd.DataFrame({
            "timestamp": timestamps,
            "temperature": np.sin(np.linspace(0, 10, 30)) * 5 + 25,
            "humidity": np.cos(np.linspace(0, 10, 30)) * 20 + 60,
            "precipitation": np.zeros(30),
            "wind_speed": np.ones(30) * 3.0,
            "wind_direction": np.ones(30) * 180.0,
            "cloud_cover": np.ones(30) * 10.0
        })
        
        feat_df = generate_base_features(df)
        
        # Check lag columns are created
        self.assertIn("temperature_lag_1", feat_df.columns)
        self.assertIn("temperature_lag_24", feat_df.columns)
        
        # Check rolling columns are created
        self.assertIn("temperature_roll_mean_6", feat_df.columns)
        self.assertIn("temperature_roll_std_6", feat_df.columns)
        
        # First 24 rows should have NaN for lag_24
        self.assertTrue(feat_df.iloc[0]["temperature_lag_24"] != feat_df.iloc[0]["temperature_lag_24"] or pd.isna(feat_df.iloc[0]["temperature_lag_24"]))
        # Row 25 should have lag_24 filled
        self.assertFalse(pd.isna(feat_df.iloc[25]["temperature_lag_24"]))

if __name__ == "__main__":
    unittest.main()
