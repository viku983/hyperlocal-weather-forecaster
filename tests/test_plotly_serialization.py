import sys
import os
import datetime
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio

# Add src directories dynamically to path
tests_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(tests_dir)
sys.path.append(os.path.join(project_root, "src"))
sys.path.append(os.path.join(project_root, "src", "data"))
sys.path.append(os.path.join(project_root, "src", "ml"))

from db import get_db_connection
from predict import run_hyperlocal_bias_correction

def check_plotly():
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
    
    if not raw_fcst_df.empty:
        raw_fcst_df["forecast_time"] = pd.to_datetime(raw_fcst_df["forecast_time"])
        raw_fcst_df = raw_fcst_df.sort_values("forecast_time").groupby("target_time").last().reset_index()
        
        fcst_df = run_hyperlocal_bias_correction(raw_fcst_df)
        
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
            fcst_df["target_time"] = fcst_df["time_parsed"].dt.strftime("%Y-%m-%d %H:%M:%S")
            
            # Ensure standard float type mapping
            for col in cols_to_keep:
                fcst_df[col] = fcst_df[col].astype(float)
            
            fcst_df["time_parsed"] = fcst_df["time_parsed"].dt.to_pydatetime()
        else:
            fcst_df["time_parsed"] = fcst_df["time_parsed"].dt.to_pydatetime()
            
        if not obs_df.empty:
            obs_df["time_parsed"] = pd.to_datetime(obs_df["timestamp"]).dt.to_pydatetime()
            
        # Create figure
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=fcst_df["target_time"],
            y=fcst_df["temperature"],
            name="Public Forecast (Open-Meteo)",
            line=dict(color="#64748b", width=2, dash="dash"),
            mode="lines",
            hovertemplate="%{y:.2f}"
        ))
        
        fig.add_trace(go.Scatter(
            x=fcst_df["target_time"],
            y=fcst_df["temperature_corrected"],
            name="Hyperlocal Calibrated (Local ML)",
            line=dict(color="#38bdf8", width=3),
            mode="lines",
            hovertemplate="%{y:.2f}"
        ))
        
        if not obs_df.empty:
            fig.add_trace(go.Scatter(
                x=obs_df["timestamp"],
                y=obs_df["temperature"],
                name="WeatherUnion Actuals",
                mode="markers+lines",
                marker=dict(color="#f43f5e", size=8),
                line=dict(color="#f43f5e", width=1.5, dash="dot"),
                hovertemplate="%{y:.2f}"
            ))
            
        fig.update_layout(
            xaxis=dict(
                title="Timestamp (IST)",
                gridcolor="#1e293b",
                tickformat="%m-%d %H:%M",
                color="#94a3b8"
            ),
            yaxis=dict(
                title="Temperature (°C)",
                gridcolor="#1e293b",
                color="#94a3b8"
            ),
            hovermode="x unified",
            plot_bgcolor="#0f172a",
            paper_bgcolor="#0f172a",
            margin=dict(l=40, r=40, t=50, b=40),
            height=400
        )
        
        print("Serializing figure to JSON...")
        try:
            js = pio.to_json(fig)
            print("Successfully serialized figure!")
            print(f"JSON length: {len(js)}")
        except Exception as e:
            print("Failed to serialize figure:", e)

if __name__ == "__main__":
    check_plotly()
