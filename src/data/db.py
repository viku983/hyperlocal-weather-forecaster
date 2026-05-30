import sqlite3
import os

DB_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "weather_hyperlocal.db")

def get_db_connection():
    """Returns a connection to the SQLite database."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    """Initializes the database tables if they do not exist."""
    conn = get_db_connection()
    cursor = conn.cursor()
    
    # 1. Historical weather (from Open-Meteo Archive)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS historical_weather (
            timestamp TEXT PRIMARY KEY,
            temperature REAL,
            humidity REAL,
            precipitation REAL,
            wind_speed REAL,
            wind_direction REAL,
            cloud_cover REAL
        )
    """)
    
    # 2. Forecast records (from Open-Meteo Forecast)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS forecast_records (
            forecast_time TEXT,
            target_time TEXT,
            temperature REAL,
            humidity REAL,
            precipitation REAL,
            precipitation_probability REAL,
            wind_speed REAL,
            wind_direction REAL,
            cloud_cover REAL,
            PRIMARY KEY (forecast_time, target_time)
        )
    """)
    
    # 3. Actual observations (from WeatherUnion with fallback)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS actual_observations (
            timestamp TEXT PRIMARY KEY,
            temperature REAL,
            humidity REAL,
            precipitation_intensity REAL,
            precipitation_accumulation REAL,
            wind_speed REAL,
            wind_direction REAL,
            source TEXT
        )
    """)
    
    conn.commit()
    conn.close()

if __name__ == "__main__":
    init_db()
    print(f"Database initialized at {DB_PATH}")
