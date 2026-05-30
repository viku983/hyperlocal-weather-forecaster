import os
import requests
import datetime
from dotenv import load_dotenv
from db import get_db_connection, init_db

# Load env variables
load_dotenv(dotenv_path=os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), ".env"))

def round_time_to_nearest_30_minutes(dt=None):
    """Rounds a datetime object to the nearest 30 minutes to prevent scheduled job overwrites."""
    if dt is None:
        dt = datetime.datetime.now()
    minute = dt.minute
    if minute < 15:
        return dt.replace(minute=0, second=0, microsecond=0)
    elif minute < 45:
        return dt.replace(minute=30, second=0, microsecond=0)
    else:
        return (dt + datetime.timedelta(hours=1)).replace(minute=0, second=0, microsecond=0)

def fetch_open_meteo_current_and_forecast(latitude, longitude):
    """
    Fetches the current weather and next 24h forecast from Open-Meteo.
    Returns: (current_dict, list_of_forecast_dicts)
    """
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "current": "temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m,wind_direction_10m,cloud_cover",
        "hourly": "temperature_2m,relative_humidity_2m,precipitation_probability,precipitation,wind_speed_10m,wind_direction_10m,cloud_cover",
        "wind_speed_unit": "ms",
        "timezone": "auto",
        "forecast_days": 2
    }
    
    try:
        response = requests.get(url, params=params)
        response.raise_for_status()
        data = response.json()
        
        # Parse current
        current_data = data.get("current", {})
        curr_time_str = current_data.get("time", "").replace("T", " ")
        if len(curr_time_str) == 16:
            curr_time_str += ":00"
            
        current_obs = {
            "timestamp": curr_time_str,
            "temperature": current_data.get("temperature_2m"),
            "humidity": current_data.get("relative_humidity_2m"),
            "precipitation_intensity": 0.0,  # Open-Meteo current precipitation is in mm
            "precipitation_accumulation": current_data.get("precipitation"),
            "wind_speed": current_data.get("wind_speed_10m"),
            "wind_direction": current_data.get("wind_direction_10m"),
            "cloud_cover": current_data.get("cloud_cover"),
            "source": "openmeteo_fallback"
        }
        
        # Parse hourly forecasts (filter for next 24h)
        hourly_data = data.get("hourly", {})
        times = hourly_data.get("time", [])
        temps = hourly_data.get("temperature_2m", [])
        humidities = hourly_data.get("relative_humidity_2m", [])
        precip_probs = hourly_data.get("precipitation_probability", [])
        precips = hourly_data.get("precipitation", [])
        wind_speeds = hourly_data.get("wind_speed_10m", [])
        wind_dirs = hourly_data.get("wind_direction_10m", [])
        clouds = hourly_data.get("cloud_cover", [])
        
        # Current forecast issuance time is now rounded
        forecast_time_str = round_time_to_nearest_30_minutes().strftime("%Y-%m-%d %H:%M:%S")
        
        forecasts = []
        for i in range(len(times)):
            t_str = times[i].replace("T", " ")
            if len(t_str) == 16:
                t_str += ":00"
                
            # Filter for targets in the next 24 hours
            target_dt = datetime.datetime.strptime(t_str, "%Y-%m-%d %H:%M:%S")
            now_dt = round_time_to_nearest_30_minutes()
            hours_diff = (target_dt - now_dt).total_seconds() / 3600.0
            
            # Save forecast if it's within +0 to +24 hours
            if 0 <= hours_diff <= 24:
                forecasts.append({
                    "forecast_time": forecast_time_str,
                    "target_time": t_str,
                    "temperature": temps[i],
                    "humidity": humidities[i],
                    "precipitation": precips[i],
                    "precipitation_probability": precip_probs[i] if i < len(precip_probs) else 0.0,
                    "wind_speed": wind_speeds[i],
                    "wind_direction": wind_dirs[i],
                    "cloud_cover": clouds[i]
                })
                
        return current_obs, forecasts
    except Exception as e:
        print(f"Error fetching Open-Meteo data: {e}")
        return None, []

def fetch_weather_union_current(latitude, longitude, api_key):
    """
    Fetches the current weather parameters from WeatherUnion.
    """
    if not api_key:
        print("Warning: WEATHERUNION_API_KEY is not set. Skipping WeatherUnion fetch.")
        return None
        
    url = "https://www.weatherunion.com/gw/weather/external/v0/get_weather_data"
    headers = {
        "x-zomato-api-key": api_key
    }
    params = {
        "latitude": latitude,
        "longitude": longitude
    }
    
    try:
        response = requests.get(url, headers=headers, params=params, timeout=10)
        # Handle cases where Zomato responds with 4xx/5xx but still JSON
        data = response.json()
        
        # Pitfall handling: status code returned as a string or integer
        status = str(data.get("status"))
        if status != "200":
            print(f"WeatherUnion API returned status {status}: {data.get('message', 'No message')}")
            return None
            
        weather_data = data.get("locality_weather_data")
        if not weather_data:
            print("WeatherUnion API response lacks locality_weather_data.")
            return None
            
        rounded_now = round_time_to_nearest_30_minutes()
        
        obs = {
            "timestamp": rounded_now.strftime("%Y-%m-%d %H:%M:%S"),
            "temperature": weather_data.get("temperature"),
            "humidity": weather_data.get("humidity"),
            "precipitation_intensity": weather_data.get("rain_intensity"),
            "precipitation_accumulation": weather_data.get("rain_accumulation"),
            "wind_speed": weather_data.get("wind_speed"),
            "wind_direction": weather_data.get("wind_direction"),
            "source": "weatherunion"
        }
        return obs
    except Exception as e:
        print(f"Error fetching WeatherUnion data: {e}")
        return None

def ingest_now():
    """Performs the hourly ingestion of WeatherUnion and Open-Meteo."""
    init_db()
    
    latitude = float(os.getenv("LATITUDE", "18.6117"))
    longitude = float(os.getenv("LONGITUDE", "73.7143"))
    api_key = os.getenv("WEATHERUNION_API_KEY")
    
    # 1. Fetch Open-Meteo current & forecasts
    om_current, forecasts = fetch_open_meteo_current_and_forecast(latitude, longitude)
    
    # 2. Fetch WeatherUnion live observations
    wu_current = fetch_weather_union_current(latitude, longitude, api_key)
    
    final_observation = None
    
    # Robust null-handling & fallbacks
    if wu_current:
        # Check if fields are null (in case of Rain-only station)
        # If null, fall back to Open-Meteo's values for those specific fields
        merged_obs = {}
        for key in ["temperature", "humidity", "wind_speed", "wind_direction"]:
            if wu_current[key] is not None:
                merged_obs[key] = wu_current[key]
            elif om_current and om_current[key] is not None:
                merged_obs[key] = om_current[key]
                print(f"WeatherUnion field '{key}' was Null. Falling back to Open-Meteo.")
            else:
                merged_obs[key] = None
                
        # Rain-specific parameters
        merged_obs["precipitation_intensity"] = wu_current.get("precipitation_intensity")
        merged_obs["precipitation_accumulation"] = wu_current.get("precipitation_accumulation")
        
        # In case rain indicators are missing, check Open-Meteo
        if merged_obs["precipitation_accumulation"] is None and om_current:
            merged_obs["precipitation_accumulation"] = om_current["precipitation_accumulation"]
            
        merged_obs["timestamp"] = wu_current["timestamp"]
        merged_obs["source"] = "weatherunion"
        final_observation = merged_obs
    else:
        # Complete fallback to Open-Meteo current
        if om_current:
            print("WeatherUnion fetch failed. Falling back completely to Open-Meteo observations.")
            # Set the timestamp to the rounded hour to match our schema
            om_current["timestamp"] = round_time_to_nearest_30_minutes().strftime("%Y-%m-%d %H:%M:%S")
            final_observation = om_current
            
    # 3. Write to database
    conn = get_db_connection()
    cursor = conn.cursor()
    
    if final_observation:
        print(f"Saving observation for {final_observation['timestamp']}: Temp={final_observation['temperature']}°C, source={final_observation['source']}")
        cursor.execute("""
            INSERT OR REPLACE INTO actual_observations 
            (timestamp, temperature, humidity, precipitation_intensity, precipitation_accumulation, wind_speed, wind_direction, source)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            final_observation["timestamp"],
            final_observation["temperature"],
            final_observation["humidity"],
            final_observation["precipitation_intensity"],
            final_observation["precipitation_accumulation"],
            final_observation["wind_speed"],
            final_observation["wind_direction"],
            final_observation["source"]
        ))
        
    if forecasts:
        print(f"Saving {len(forecasts)} forecast hours issued at {forecasts[0]['forecast_time']}.")
        for f in forecasts:
            cursor.execute("""
                INSERT OR REPLACE INTO forecast_records
                (forecast_time, target_time, temperature, humidity, precipitation, precipitation_probability, wind_speed, wind_direction, cloud_cover)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                f["forecast_time"],
                f["target_time"],
                f["temperature"],
                f["humidity"],
                f["precipitation"],
                f["precipitation_probability"],
                f["wind_speed"],
                f["wind_direction"],
                f["cloud_cover"]
            ))
            
    conn.commit()
    conn.close()
    print("Ingestion completed successfully.")

if __name__ == "__main__":
    ingest_now()
