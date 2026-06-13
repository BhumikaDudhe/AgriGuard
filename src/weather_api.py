# src/weather_api.py
"""
Weather Data Fetcher using OpenWeatherMap API
Provides real-time: temperature, humidity, rainfall, wind, UV index
"""

import os
import requests
from dotenv import load_dotenv
load_dotenv()

OPENWEATHER_BASE_URL = "https://api.openweathermap.org/data/2.5"


def _get_api_key() -> str:
    """
    Read API key fresh each call so it picks up .env changes
    without restarting Flask. Also checks both .env and system env.
    """
    load_dotenv(override=True)   # reload .env on every call
    key = os.getenv("OPENWEATHER_API_KEY", "").strip()
    return key


def get_weather_by_city(city: str) -> dict:
    """
    Fetch current weather for a city name.
    Returns: {temperature, humidity, rainfall, description, wind_speed, ...}
    """
    api_key ="9f02577149f21fafc694d8a517c41e27"

    if not api_key:
        return {
            **_default_weather_data(city),
            "error": "OPENWEATHER_API_KEY not set in .env file",
            "fix": "Add OPENWEATHER_API_KEY=your_key to your .env file and restart the app"
        }

    try:
        url = f"{OPENWEATHER_BASE_URL}/weather"
        params = {
            "q": city,
            "appid": api_key,
            "units": "metric"  # Celsius
        }
        response = requests.get(url, params=params, timeout=10)
        data = response.json()

        if response.status_code != 200:
            return _default_weather_data(city)

        # Extract rainfall (may not be present if no rain)
        rainfall = 0.0
        if 'rain' in data:
            rainfall = data['rain'].get('1h', data['rain'].get('3h', 0.0))

        return {
            "city": data.get('name', city),
            "country": data.get('sys', {}).get('country', ''),
            "temperature": round(data['main']['temp'], 1),
            "feels_like": round(data['main']['feels_like'], 1),
            "humidity": data['main']['humidity'],
            "pressure": data['main']['pressure'],
            "rainfall_mm": round(rainfall, 2),
            "wind_speed_kmh": round(data['wind']['speed'] * 3.6, 1),
            "description": data['weather'][0]['description'].title(),
            "icon_code": data['weather'][0]['icon'],
            "visibility_km": round(data.get('visibility', 10000) / 1000, 1),
            "source": "openweathermap",
            "success": True
        }

    except requests.exceptions.Timeout:
        return {**_default_weather_data(city), "error": "Request timed out"}
    except Exception as e:
        return {**_default_weather_data(city), "error": str(e)}


def get_weather_by_coordinates(lat: float, lon: float) -> dict:
    """Fetch weather by GPS coordinates."""
    api_key = _get_api_key()
    if not api_key:
        return _default_weather_data(f"{lat},{lon}")

    try:
        url = f"{OPENWEATHER_BASE_URL}/weather"
        params = {
            "lat": lat,
            "lon": lon,
            "appid": api_key,
            "units": "metric"
        }
        response = requests.get(url, params=params, timeout=10)
        data = response.json()

        if response.status_code != 200:
            return _default_weather_data(f"{lat},{lon}")

        rainfall = 0.0
        if 'rain' in data:
            rainfall = data['rain'].get('1h', data['rain'].get('3h', 0.0))

        return {
            "city": data.get('name', 'Unknown'),
            "temperature": round(data['main']['temp'], 1),
            "humidity": data['main']['humidity'],
            "rainfall_mm": round(rainfall, 2),
            "wind_speed_kmh": round(data['wind']['speed'] * 3.6, 1),
            "description": data['weather'][0]['description'].title(),
            "icon_code": data['weather'][0]['icon'],
            "source": "openweathermap",
            "success": True
        }

    except Exception as e:
        return {**_default_weather_data(f"{lat},{lon}"), "error": str(e)}


def _default_weather_data(location: str) -> dict:
    """Return default/fallback weather when API is unavailable."""
    return {
        "city": location,
        "temperature": 28.0,
        "feels_like": 30.0,
        "humidity": 65,
        "pressure": 1013,
        "rainfall_mm": 2.5,
        "wind_speed_kmh": 12.0,
        "description": "Partly Cloudy (Default)",
        "icon_code": "03d",
        "visibility_km": 10.0,
        "source": "default_fallback",
        "success": False,
        "note": "Add OPENWEATHER_API_KEY to .env for real weather data"
    }
