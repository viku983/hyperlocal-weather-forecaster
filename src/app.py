import streamlit as st
import pandas as pd
import numpy as np
import os
import sys
import datetime
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from dotenv import load_dotenv

# Force reload dotenv values on every Streamlit rerun to pick up edits
load_dotenv(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env"), override=True)


# Include project directories in path
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"))
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "ml"))

from db import get_db_connection, DB_PATH
from ingest_weather import ingest_now
from train import train_bias_correctors
from predict import get_latest_observation, get_latest_raw_forecast, run_hyperlocal_bias_correction
from historical_loader import bootstrap_historical_data

# Page config
st.set_page_config(
    page_title="Hyperlocal Weather Engine",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for premium styling (glassmorphism look, custom typography, etc.)
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
    }
    
    .main {
        background-color: #0f172a;
        color: #f8fafc;
    }
    
    .stCard {
        background: rgba(30, 41, 59, 0.7);
        backdrop-filter: blur(10px);
        border: 1px solid rgba(255, 255, 255, 0.05);
        border-radius: 12px;
        padding: 20px;
        box-shadow: 0 4px 6px -1px rgb(0 0 0 / 0.1), 0 2px 4px -2px rgb(0 0 0 / 0.1);
        margin-bottom: 20px;
    }
    
    h1, h2, h3 {
        font-weight: 800;
        letter-spacing: -0.025em;
        background: linear-gradient(135deg, #38bdf8 0%, #818cf8 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    
    .metric-value {
        font-size: 2.25rem;
        font-weight: 800;
        color: #38bdf8;
        line-height: 1;
    }
    
    .metric-label {
        font-size: 0.875rem;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 5px;
    }
    
    .metric-sub {
        font-size: 0.75rem;
        color: #64748b;
        margin-top: 4px;
    }
</style>
""", unsafe_allow_html=True)

# Helper function to render cards
def metric_card(label, value, subtext="", col=st):
    with col:
        st.markdown(f"""
        <div class="stCard">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-sub">{subtext}</div>
        </div>
        """, unsafe_allow_html=True)

# Sidebar Orchestration
st.sidebar.markdown("## ⚙️ Control Center")

# Coordinates Configuration (read from environment or default)
lat = float(os.getenv("LATITUDE", "18.6117"))
lon = float(os.getenv("LONGITUDE", "73.7143"))
has_key = bool(os.getenv("WEATHERUNION_API_KEY"))

# Show dynamic messages from session state across reruns
if "sidebar_success" in st.session_state:
    st.sidebar.success(st.session_state.pop("sidebar_success"))
if "sidebar_error" in st.session_state:
    st.sidebar.error(st.session_state.pop("sidebar_error"))

st.sidebar.markdown(f"""
**Location Details**  
📍 Pune, India  
🌐 Lat: `{lat}` | Lon: `{lon}`  
🔑 WeatherUnion Key: {"🟢 Configured" if has_key else "🔴 Missing"}
""")

st.sidebar.divider()

# Ingestion Controls
if st.sidebar.button("⚡ Fetch Latest Live Data", use_container_width=True):
    with st.spinner("Fetching from APIs..."):
        try:
            ingest_now()
            st.session_state["sidebar_success"] = "Ingested current conditions & forecasts!"
            st.rerun()
        except Exception as e:
            st.sidebar.error(f"Ingestion failed: {e}")

# Retraining Controls
if st.sidebar.button("🔄 Retrain Bias Correction Models", use_container_width=True):
    with st.spinner("Training XGBoost bias correctors..."):
        try:
            bias_ok = train_bias_correctors()
            if bias_ok:
                st.session_state["sidebar_success"] = "Bias correction models successfully retrained!"
                st.rerun()
            else:
                st.sidebar.error("Model training failed.")
        except Exception as e:
            st.sidebar.error(f"Training failed: {e}")

# Bootstrapping Controls
st.sidebar.markdown("### 🗄️ Database Bootstrap")
col1, col2 = st.sidebar.columns(2)
with col1:
    b_start = st.text_input("Start Date", value="2025-01-01")
with col2:
    b_end = st.text_input("End Date", value="2025-01-10")
    
if st.sidebar.button("🚀 Bootstrap Historical Data", use_container_width=True):
    with st.spinner("Loading Open-Meteo historical archive..."):
        try:
            ok = bootstrap_historical_data(lat, lon, start_date=b_start, end_date=b_end)
            if ok:
                st.session_state["sidebar_success"] = "Bootstrapping completed!"
                st.rerun()
            else:
                st.sidebar.error("Bootstrapping failed.")
        except Exception as e:
            st.sidebar.error(f"Bootstrap failed: {e}")

st.sidebar.divider()
db_exists = os.path.exists(DB_PATH)
st.sidebar.markdown(f"**Database Status**: {'🟢 Ready' if db_exists else '🔴 Missing'}")
if db_exists:
    conn = get_db_connection()
    c_hist = conn.execute("SELECT COUNT(*) FROM historical_weather").fetchone()[0]
    c_fc = conn.execute("SELECT COUNT(*) FROM forecast_records").fetchone()[0]
    c_obs = conn.execute("SELECT COUNT(*) FROM actual_observations").fetchone()[0]
    conn.close()
    
    st.sidebar.markdown(f"""
    - Historical hours: `{c_hist}`
    - Forecast records: `{c_fc}`
    - Actual observations: `{c_obs}`
    """)

# MAIN PANEL
st.title("⚡ Hyperlocal Weather Engine")
st.markdown("Predicting local microclimates through Model Output Statistics (MOS) on XGBoost.")

# 1. Live WeatherUnion Dashboard
st.subheader("📍 Current Local Conditions (Pune)")

obs_df = get_latest_observation()
if not obs_df.empty:
    obs = obs_df.iloc[0]
    source = obs["source"]
    time_str = obs["timestamp"]
    
    c1, c2, c3, c4 = st.columns(4)
    metric_card(
        "Temperature", 
        f"{obs['temperature']:.1f}°C" if obs["temperature"] is not None else "--", 
        f"Source: {source} at {time_str}", 
        c1
    )
    metric_card(
        "Humidity", 
        f"{obs['humidity']:.0f}%" if obs["humidity"] is not None else "--", 
        f"Source: {source}", 
        c2
    )
    metric_card(
        "Wind Speed", 
        f"{obs['wind_speed']:.2f} m/s" if obs["wind_speed"] is not None else "--", 
        f"Direction: {obs['wind_direction']}°", 
        c3
    )
    
    # Rain
    rain_val = "--"
    sub_text = "No precipitation"
    if obs["precipitation_intensity"] is not None:
        rain_val = f"{obs['precipitation_intensity']:.2f} mm/m"
        sub_text = f"Accumulation: {obs['precipitation_accumulation']} mm"
    elif obs["precipitation_accumulation"] is not None:
        rain_val = f"{obs['precipitation_accumulation']:.1f} mm"
        sub_text = "Accumulation today"
        
    metric_card("Precipitation", rain_val, sub_text, c4)
else:
    st.info("No current observations found in database. Run ingestion from the sidebar first.")

# 2. Hyperlocal Forecast Visualizer
st.subheader("📈 Interactive Forecast Calibrator")
st.markdown("Explore and compare temperature, humidity, and wind speed calibrations across a custom time horizon (hover your cursor over the chart to see stock-market style values).")

# Slider controls
col_past, col_future = st.columns(2)
with col_past:
    hours_past = st.slider("Historical observations range (hours in past)", min_value=1, max_value=48, value=12, step=1)
with col_future:
    hours_future = st.slider("Forecast lookahead range (hours in future)", min_value=6, max_value=48, value=12, step=1)

current_time = datetime.datetime.now()
start_time = current_time - datetime.timedelta(hours=hours_past)
end_time = current_time + datetime.timedelta(hours=hours_future)

# 1. Fetch observations
conn = get_db_connection()
obs_query = """
    SELECT timestamp, temperature, humidity, wind_speed 
    FROM actual_observations 
    WHERE datetime(timestamp) >= datetime(?) AND datetime(timestamp) <= datetime(?)
    ORDER BY timestamp ASC
"""
obs_df = pd.read_sql_query(obs_query, conn, params=(start_time.strftime("%Y-%m-%d %H:%M:%S"), current_time.strftime("%Y-%m-%d %H:%M:%S")))

# 2. Fetch forecast records for target time range [start_time, end_time]
fc_query = """
    SELECT target_time, forecast_time, temperature, humidity, wind_speed, wind_direction, cloud_cover
    FROM forecast_records
    WHERE datetime(target_time) >= datetime(?) AND datetime(target_time) <= datetime(?)
"""
raw_fcst_df = pd.read_sql_query(fc_query, conn, params=(start_time.strftime("%Y-%m-%d %H:%M:%S"), end_time.strftime("%Y-%m-%d %H:%M:%S")))
conn.close()

if not raw_fcst_df.empty:
    # Deduplicate forecast records: keep only the latest forecast run for each target time
    raw_fcst_df["forecast_time"] = pd.to_datetime(raw_fcst_df["forecast_time"])
    raw_fcst_df = raw_fcst_df.sort_values("forecast_time").groupby("target_time").last().reset_index()
    
    # Run bias corrector
    fcst_df = run_hyperlocal_bias_correction(raw_fcst_df)
    
    # Format time column & resample to 30-minute intervals to align with observations on hover
    fcst_df["time_parsed"] = pd.to_datetime(fcst_df["target_time"])
    fcst_df = fcst_df.sort_values("time_parsed")
    
    if len(fcst_df) > 1:
        fcst_df = fcst_df.set_index("time_parsed")
        # Keep only the numeric columns needed for charts and the table
        cols_to_keep = [
            "temperature", "temperature_corrected", 
            "humidity", "humidity_corrected", 
            "wind_speed", "wind_speed_corrected", 
            "cloud_cover"
        ]
        # Filter list to only columns that exist in the dataframe
        cols_to_keep = [c for c in cols_to_keep if c in fcst_df.columns]
        
        fcst_df = fcst_df[cols_to_keep].resample("30min").interpolate(method="linear").reset_index()
        fcst_df["target_time"] = fcst_df["time_parsed"].dt.strftime("%Y-%m-%d %H:%M:%S")
        # Convert numeric columns to standard float type to prevent Plotly/Streamlit serialization issues
        for col in cols_to_keep:
            fcst_df[col] = fcst_df[col].astype(float)
        fcst_df["time_parsed"] = fcst_df["time_parsed"].dt.to_pydatetime()
    else:
        fcst_df["time_parsed"] = fcst_df["time_parsed"].dt.to_pydatetime()
    
    if not obs_df.empty:
        obs_df["time_parsed"] = pd.to_datetime(obs_df["timestamp"]).dt.to_pydatetime()
        
    # Display tabbed charts for parameters
    tab1, tab2, tab3 = st.tabs(["🌡️ Temperature", "💧 Humidity", "💨 Wind Speed"])
    
    # Helper to render interactive Plotly chart with stock-market tooltip
    def render_plotly_chart(title, fcst_df, obs_df, param_col, corrected_col, param_label, unit_str, color_corrected):
        fig = go.Figure()
        
        # 1. Add Raw Public Forecast Line using string target_time
        fig.add_trace(go.Scatter(
            x=fcst_df["target_time"],
            y=fcst_df[param_col],
            name="Public Forecast (Open-Meteo)",
            line=dict(color="#64748b", width=2, dash="dash"),
            mode="lines",
            hovertemplate="%{y:.2f}"
        ))
        
        # 2. Add Hyperlocal Calibrated Line using string target_time
        fig.add_trace(go.Scatter(
            x=fcst_df["target_time"],
            y=fcst_df[corrected_col],
            name="Bias-Corrected Forecast (MOS)",
            line=dict(color=color_corrected, width=3),
            mode="lines",
            hovertemplate="%{y:.2f}"
        ))
        
        # 3. Add WeatherUnion Observation Scatter + Line using string timestamp
        if not obs_df.empty:
            fig.add_trace(go.Scatter(
                x=obs_df["timestamp"],
                y=obs_df[param_col],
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
                title=f"{param_label} ({unit_str})",
                gridcolor="#1e293b",
                color="#94a3b8"
            ),
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=1.02,
                xanchor="right",
                x=1,
                font=dict(color="#f8fafc")
            ),
            hovermode="x unified", # stock-market-style tooltip!
            plot_bgcolor="#0f172a",
            paper_bgcolor="#0f172a",
            margin=dict(l=40, r=40, t=50, b=40),
            height=400
        )
        st.plotly_chart(fig, use_container_width=True)

    with tab1:
        render_plotly_chart("Temperature Forecast Correction", fcst_df, obs_df, "temperature", "temperature_corrected", "Temperature", "°C", "#38bdf8")
        
    with tab2:
        render_plotly_chart("Relative Humidity Forecast Correction", fcst_df, obs_df, "humidity", "humidity_corrected", "Humidity", "%", "#10b981")
        
    with tab3:
        render_plotly_chart("Wind Speed Forecast Correction", fcst_df, obs_df, "wind_speed", "wind_speed_corrected", "Wind Speed", "m/s", "#f59e0b")
        
    # Table of values
    with st.expander("👁️ View Full Forecast Grid Table"):
        show_df = fcst_df[["target_time", "temperature", "temperature_corrected", "humidity", "humidity_corrected", "wind_speed", "wind_speed_corrected", "cloud_cover"]].copy()
        show_df.columns = ["Target Time", "Raw Temp (°C)", "Calibrated Temp (°C)", "Raw Humid (%)", "Calibrated Humid (%)", "Raw Wind (m/s)", "Calibrated Wind (m/s)", "Cloud Cover (%) (Uncalibrated)"]
        st.dataframe(show_df, hide_index=True)
else:
    st.info("No forecast data in database. Trigger an ingestion to load forecasts.")

# 4. Calibration Stats
st.subheader("📊 Microclimate Bias Analysis")
conn = get_db_connection()
forecasts_df = pd.read_sql_query("SELECT * FROM forecast_records", conn)
actuals_df = pd.read_sql_query("SELECT * FROM actual_observations", conn)
conn.close()

if not forecasts_df.empty and not actuals_df.empty:
    from features import create_bias_dataset
    merged = create_bias_dataset(forecasts_df, actuals_df)
    
    if not merged.empty:
        col_err1, col_err2 = st.columns(2)
        with col_err1:
            # Temp error distribution
            temp_error = merged["temperature_act"] - merged["temperature_fc"]
            fig, ax = plt.subplots(figsize=(6, 3))
            ax.hist(temp_error, bins=15, color="#38bdf8", alpha=0.7, edgecolor="#0f172a")
            ax.axvline(0, color="red", linestyle=":", linewidth=2)
            ax.set_title("Temperature Forecast Errors (Local Station - Public Forecast)", color="#f8fafc")
            ax.set_xlabel("Deviation (°C)", color="#94a3b8")
            ax.grid(True, color="#1e293b", linestyle=":")
            fig.patch.set_facecolor('#0f172a')
            ax.set_facecolor('#0f172a')
            st.pyplot(fig)
            
        with col_err2:
            st.markdown(f"""
            #### 📊 System Alignment Calibration Stats
            - Total Paired Observation Hours: `{len(merged)} hours`
            - **Average Temperature Error**: `{temp_error.mean():+.2f}°C` (Standard Deviation: `±{temp_error.std():.2f}°C`)
            - **Max Temperature Deviation**: `{temp_error.abs().max():.2f}°C`
            """)
            
            # Show a brief table of error means
            error_data = []
            for target in ["temperature", "humidity", "wind_speed"]:
                act_col = f"{target}_act"
                fc_col = f"{target}_fc"
                if act_col in merged.columns and fc_col in merged.columns:
                    diff = merged[act_col] - merged[fc_col]
                    error_data.append({
                        "Parameter": target.capitalize(),
                        "Mean Absolute Error (MAE)": f"{diff.abs().mean():.2f}",
                        "Average Offset (Local - Public)": f"{diff.mean():+.2f}"
                    })
            st.dataframe(pd.DataFrame(error_data), hide_index=True)
    else:
        st.info("Waiting for aligned timestamps (forecasted targets vs actual observations) to compute bias trends.")
else:
    st.info("More ingestion runs are required to align public forecast targets with local weather station actuals.")

# 5. Database Explorer
st.divider()
st.subheader("🗄️ Database Explorer")
st.markdown("Inspect raw database records or execute custom SQL queries against the local SQLite database.")

if os.path.exists(DB_PATH):
    # Retrieve all tables
    conn = get_db_connection()
    tables = [row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'").fetchall()]
    conn.close()
    
    explorer_tab1, explorer_tab2 = st.tabs(["📊 Browse Tables", "🔍 SQL Query Console"])
    
    with explorer_tab1:
        if tables:
            selected_table = st.selectbox("Select Table to View", tables)
            col_rows, col_sort = st.columns(2)
            with col_rows:
                num_rows = st.slider("Number of rows", min_value=5, max_value=500, value=50, step=5)
            with col_sort:
                sort_order = st.selectbox("Sort Order", ["Newest First", "Oldest First"])
                
            # Get table columns to identify sorting column
            conn = get_db_connection()
            col_info = conn.execute(f"PRAGMA table_info({selected_table})").fetchall()
            cols = [c[1] for c in col_info]
            
            # Determine sorting clause
            sort_col = None
            if "timestamp" in cols:
                sort_col = "timestamp"
            elif "forecast_time" in cols:
                sort_col = "forecast_time"
            
            order_clause = ""
            if sort_col:
                order_clause = f"ORDER BY {sort_col} {'DESC' if sort_order == 'Newest First' else 'ASC'}"
                
            query = f"SELECT * FROM {selected_table} {order_clause} LIMIT {num_rows}"
            try:
                df = pd.read_sql_query(query, conn)
                st.markdown(f"**Query executed:** `{query}`")
                st.dataframe(df, use_container_width=True)
                
                # Download CSV option
                csv = df.to_csv(index=False).encode('utf-8')
                st.download_button(
                    label="📥 Download Table Data as CSV",
                    data=csv,
                    file_name=f"{selected_table}_export.csv",
                    mime="text/csv",
                )
            except Exception as e:
                st.error(f"Error querying table: {e}")
            finally:
                conn.close()
        else:
            st.info("No tables found in the database.")
            
    with explorer_tab2:
        st.markdown("Write and run custom SQLite SELECT queries directly against the database.")
        default_query = f"SELECT * FROM actual_observations LIMIT 10"
        user_query = st.text_area("SQL Query", value=default_query, height=100)
        
        if st.button("Run Query", type="primary"):
            conn = get_db_connection()
            try:
                # Basic check to avoid unsafe mutations
                query_upper = user_query.strip().upper()
                if any(kw in query_upper for kw in ["DROP", "DELETE", "UPDATE", "INSERT", "ALTER", "CREATE", "REPLACE"]):
                    st.warning("Only read queries (SELECT) are supported through this console.")
                else:
                    res_df = pd.read_sql_query(user_query, conn)
                    st.success(f"Success! Returned {len(res_df)} rows.")
                    st.dataframe(res_df, use_container_width=True)
                    
                    csv = res_df.to_csv(index=False).encode('utf-8')
                    st.download_button(
                        label="📥 Download Query Results as CSV",
                        data=csv,
                        file_name="query_results.csv",
                        mime="text/csv",
                    )
            except Exception as e:
                st.error(f"SQL Error: {e}")
            finally:
                conn.close()
else:
    st.error("Database file not found.")

