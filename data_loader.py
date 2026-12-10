"""
Data Loader Module
==================
Handles robust ingestion of CSV files from local paths or Streamlit file uploaders.
Performs smart column mapping, schema detection, and input validation without crashing.
"""

import os
import io
import pandas as pd
from typing import Tuple, Dict, Optional, Any

# Flexible aliases for smart column detection
TRAFFIC_COLUMN_ALIASES = {
    "date": ["date", "datetime", "timestamp", "recorded_at", "record_date", "day"],
    "time": ["time", "record_time", "hour_of_day", "timestamp_time"],
    "location": ["location", "road_name", "street", "junction", "corridor", "place"],
    "city": ["city", "district", "metro_area", "region", "zone", "state"],
    "traffic_density": ["traffic_density", "density", "congestion_index", "traffic_volume_density", "density_score"],
    "average_speed": ["average_speed", "avg_speed", "speed", "mean_speed", "vehicle_speed_kmh"],
    "vehicle_count": ["vehicle_count", "vehicles", "volume", "total_vehicles", "traffic_count", "car_count"],
    "road_type": ["road_type", "road_class", "road_category", "type_of_road", "highway_type"],
    "weather": ["weather", "weather_condition", "weather_type", "climate", "atmosphere"]
}

ACCIDENT_COLUMN_ALIASES = {
    "accident_id": ["accident_id", "id", "incident_id", "case_id", "report_id", "collision_id"],
    "date": ["date", "accident_date", "datetime", "timestamp", "crash_date"],
    "time": ["time", "accident_time", "crash_time", "time_of_day"],
    "location": ["location", "accident_location", "road", "street", "junction", "spot"],
    "city": ["city", "district", "metro_area", "region", "zone", "municipality"],
    "road_type": ["road_type", "road_class", "road_category", "street_type"],
    "weather": ["weather", "weather_condition", "weather_type", "environmental_condition"],
    "vehicles_involved": ["vehicles_involved", "num_vehicles", "vehicle_count", "number_of_vehicles", "vehicles_count"],
    "accident_severity": ["accident_severity", "severity", "injury_severity", "crash_severity", "severity_level"],
    "casualties": ["casualties", "total_casualties", "injuries_and_fatalities", "casualties_count", "victims", "fatalities"],
    "latitude": ["latitude", "lat", "coord_lat", "y"],
    "longitude": ["longitude", "long", "lon", "lng", "coord_lon", "x"],
    "vehicle_type": ["primary_vehicle_type", "vehicle_type", "vehicle_category", "vehicle_involved", "transport_mode"]
}


def detect_columns(df: pd.DataFrame, alias_map: Dict[str, list]) -> Dict[str, Optional[str]]:
    """
    Fuzzy-matches dataframe columns against known alias dictionaries.
    Returns a mapping of standard_name -> matched_actual_column_name.
    """
    actual_cols = {str(col).strip().lower().replace(" ", "_"): col for col in df.columns}
    mapping = {}

    for standard_name, aliases in alias_map.items():
        matched = None
        for alias in aliases:
            cleaned_alias = alias.lower().replace(" ", "_")
            if cleaned_alias in actual_cols:
                matched = actual_cols[cleaned_alias]
                break
        
        # Second pass: substring search if exact alias not found
        if not matched:
            for clean_col_name, original_col_name in actual_cols.items():
                if standard_name in clean_col_name or clean_col_name in standard_name:
                    matched = original_col_name
                    break
                    
        mapping[standard_name] = matched

    return mapping


def load_csv_data(file_source: Any) -> Tuple[Optional[pd.DataFrame], Optional[str]]:
    """
    Reads a CSV file from either a file path, file-like object, or Streamlit UploadedFile.
    Tries multiple encodings to avoid encoding errors.
    """
    if file_source is None:
        return None, "No file source provided."

    encodings = ["utf-8", "latin1", "iso-8859-1", "cp1252"]
    df = None
    last_error = None

    for enc in encodings:
        try:
            if isinstance(file_source, (str, os.PathLike)):
                if not os.path.exists(file_source):
                    return None, f"File path does not exist: {file_source}"
                df = pd.read_csv(file_source, encoding=enc)
            else:
                # Handle Streamlit UploadedFile or BytesIO
                file_source.seek(0)
                df = pd.read_csv(file_source, encoding=enc)
            break
        except Exception as e:
            last_error = str(e)
            continue

    if df is None:
        return None, f"Failed to parse CSV file: {last_error}"

    if df.empty:
        return None, "Uploaded CSV file is completely empty."

    return df, None


def load_traffic_dataset(file_source: Any) -> Tuple[Optional[pd.DataFrame], Dict[str, Optional[str]], list]:
    """
    Loads traffic dataset, runs schema detection, and checks for critical missing fields.
    """
    df, err = load_csv_data(file_source)
    if err or df is None:
        return None, {}, [err or "Failed to load traffic dataset."]

    mapping = detect_columns(df, TRAFFIC_COLUMN_ALIASES)
    missing_warnings = []
    
    # Check for helpful fields
    if not mapping.get("traffic_density") and not mapping.get("vehicle_count"):
        missing_warnings.append("Neither 'Traffic_Density' nor 'Vehicle_Count' was detected. Some congestion charts may be limited.")
    if not mapping.get("date"):
        missing_warnings.append("'Date' column was not identified. Temporal trend analysis will be limited.")

    return df, mapping, missing_warnings


def load_accident_dataset(file_source: Any) -> Tuple[Optional[pd.DataFrame], Dict[str, Optional[str]], list]:
    """
    Loads accident dataset, runs schema detection, and checks for critical missing fields.
    """
    df, err = load_csv_data(file_source)
    if err or df is None:
        return None, {}, [err or "Failed to load accident dataset."]

    mapping = detect_columns(df, ACCIDENT_COLUMN_ALIASES)
    missing_warnings = []

    if not mapping.get("accident_severity"):
        missing_warnings.append("'Accident_Severity' column was not detected. Severity distribution analysis may fall back to counts.")
    if not mapping.get("latitude") or not mapping.get("longitude"):
        missing_warnings.append("Geographical coordinates ('Latitude' and 'Longitude') not found. Geospatial map will be replaced by bar chart hotspots.")

    return df, mapping, missing_warnings
