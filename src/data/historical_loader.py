import requests
import datetime
from db import get_db_connection, init_db

def bootstrap_historical_data(latitude, longitude, start_date=None, end_date=None):
    """
    Fetches historical data from Open-Meteo Archive API and loads it into the database.
    """
    init_db()
    
    if not start_date:
        start_date = "2023-01-01"
    if not end_date:
        # Fetch up to 3 days ago, since Archive API is updated daily with a delay
        today = datetime.date.today()
        end_date = (today - datetime.timedelta(days=3)).strftime("%Y-%m-%d")
        
    print(f"Bootstrapping historical weather data for ({latitude}, {longitude}) from {start_date} to {end_date}...")
    
    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "start_date": start_date,
        "end_date": end_date,
        "hourly": "temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m,wind_direction_10m,cloud_cover",
        "wind_speed_unit": "ms",
        "timezone": "auto"
    }
    
    try:
        response = requests.get(url, params=params)
        response.raise_for_status()
        data = response.json()
        
        if "hourly" not in data:
            print("Error: No hourly data returned from Open-Meteo Archive.")
            return False
            
        hourly = data["hourly"]
        times = hourly["time"]
        temps = hourly["temperature_2m"]
        humidities = hourly["relative_humidity_2m"]
        precips = hourly["precipitation"]
        wind_speeds = hourly["wind_speed_10m"]
        wind_dirs = hourly["wind_direction_10m"]
        clouds = hourly["cloud_cover"]
        
        records = []
        for i in range(len(times)):
            # Normalize ISO timestamp e.g. 2023-01-01T00:00 -> 2023-01-01 00:00:00
            t_str = times[i].replace("T", " ")
            if len(t_str) == 16:
                t_str += ":00"
                
            records.append((
                t_str,
                temps[i],
                humidities[i],
                precips[i],
                wind_speeds[i],
                wind_dirs[i],
                clouds[i]
            ))
            
        conn = get_db_connection()
        cursor = conn.cursor()
        
        cursor.executemany("""
            INSERT OR REPLACE INTO historical_weather 
            (timestamp, temperature, humidity, precipitation, wind_speed, wind_direction, cloud_cover)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, records)
        
        conn.commit()
        count = cursor.rowcount
        conn.close()
        
        print(f"Successfully loaded {len(records)} historical hourly records (Inserted/Replaced: {count}) into database.")
        return True
        
    except Exception as e:
        print(f"Failed to bootstrap historical data: {e}")
        return False

if __name__ == "__main__":
    # Test loading Pune history
    bootstrap_historical_data(18.6117, 73.7143, "2025-01-01", "2025-01-10")
