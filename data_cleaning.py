"""
Data Cleaning and Preprocessing Module
======================================
Cleans, standardizes, handles missing values, removes duplicates,
converts datetimes, normalizes categorical columns, and extracts temporal features.
"""

import pandas as pd
import numpy as np
from typing import Tuple, Dict, Any, List

def clean_traffic_data(raw_df: pd.DataFrame, col_map: Dict[str, str]) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Standardizes and cleans traffic dataset based on detected columns.
    Returns (cleaned_df, cleaning_report).
    """
    df = raw_df.copy()
    initial_rows = len(df)
    report = {
        "initial_rows": initial_rows,
        "duplicates_removed": 0,
        "missing_imputed": {},
        "derived_columns": []
    }

    # 1. Remove duplicate records
    df = df.drop_duplicates()
    duplicates_removed = initial_rows - len(df)
    report["duplicates_removed"] = duplicates_removed

    # 2. Standardize column names based on mapping
    rename_dict = {}
    for standard_key, actual_col in col_map.items():
        if actual_col and actual_col in df.columns:
            target_name = standard_key.title().replace("_", " ")
            # Use specific target names
            name_mappings = {
                "date": "Date",
                "time": "Time",
                "location": "Location",
                "city": "City",
                "traffic_density": "Traffic_Density",
                "average_speed": "Average_Speed",
                "vehicle_count": "Vehicle_Count",
                "road_type": "Road_Type",
                "weather": "Weather"
            }
            clean_target = name_mappings.get(standard_key, standard_key.capitalize())
            rename_dict[actual_col] = clean_target

    df = df.rename(columns=rename_dict)

    # 3. Handle Datetime
    if "Date" in df.columns:
        df["Date_Raw"] = df["Date"]
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
        df["Year"] = df["Date"].dt.year
        df["Month"] = df["Date"].dt.month
        df["Month_Name"] = df["Date"].dt.strftime("%b")
        df["Day"] = df["Date"].dt.day
        df["Day_Of_Week"] = df["Date"].dt.day_name()
        df["Is_Weekend"] = df["Date"].dt.dayofweek.isin([5, 6])
        report["derived_columns"].extend(["Year", "Month", "Month_Name", "Day_Of_Week", "Is_Weekend"])

    # 4. Handle Time and Hour extraction
    if "Time" in df.columns:
        time_series = df["Time"].astype(str).str.strip()
        # Extract hour
        def extract_hour(val):
            try:
                if ":" in val:
                    parts = val.split(":")
                    return int(parts[0]) % 24
                val_num = float(val)
                return int(val_num) % 24
            except Exception:
                return np.nan

        df["Hour"] = time_series.apply(extract_hour)
        if df["Hour"].isna().all() and "Date" in df.columns and pd.api.types.is_datetime64_any_dtype(df["Date"]):
            df["Hour"] = df["Date"].dt.hour
        report["derived_columns"].append("Hour")
    elif "Date" in df.columns and pd.api.types.is_datetime64_any_dtype(df["Date"]):
        df["Hour"] = df["Date"].dt.hour
        report["derived_columns"].append("Hour")

    # Time slot
    if "Hour" in df.columns:
        def categorize_slot(h):
            if pd.isna(h):
                return "Unknown"
            if 6 <= h < 11:
                return "Morning Peak (6-11)"
            elif 11 <= h < 16:
                return "Mid-Day (11-16)"
            elif 16 <= h < 21:
                return "Evening Peak (16-21)"
            else:
                return "Night / Early Morning (21-6)"
        df["Time_Slot"] = df["Hour"].apply(categorize_slot)
        report["derived_columns"].append("Time_Slot")

    # 5. Clean & Impute Numerical Columns
    num_cols = ["Traffic_Density", "Average_Speed", "Vehicle_Count"]
    for col in num_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
            missing_count = int(df[col].isna().sum())
            if missing_count > 0:
                median_val = df[col].median()
                df[col] = df[col].fillna(median_val if not pd.isna(median_val) else 0)
                report["missing_imputed"][col] = f"{missing_count} missing filled with median ({round(median_val, 2) if not pd.isna(median_val) else 0})"

    # 6. Congestion Level logic
    if "Traffic_Density" in df.columns:
        def compute_congestion(d):
            if pd.isna(d):
                return "Moderate"
            if d >= 65:
                return "High"
            elif d >= 40:
                return "Moderate"
            else:
                return "Low"
        if "Congestion_Level" not in df.columns:
            df["Congestion_Level"] = df["Traffic_Density"].apply(compute_congestion)
            report["derived_columns"].append("Congestion_Level")

    # 7. Normalize Categorical Columns
    cat_cols = ["City", "Location", "Road_Type", "Weather", "Congestion_Level"]
    for col in cat_cols:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip().str.title()
            df[col] = df[col].replace({"Nan": "Unknown", "None": "Unknown", "": "Unknown"})

    report["final_rows"] = len(df)
    return df, report


def clean_accident_data(raw_df: pd.DataFrame, col_map: Dict[str, str]) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Standardizes and cleans road accident dataset.
    Returns (cleaned_df, cleaning_report).
    """
    df = raw_df.copy()
    initial_rows = len(df)
    report = {
        "initial_rows": initial_rows,
        "duplicates_removed": 0,
        "missing_imputed": {},
        "derived_columns": []
    }

    # 1. Remove duplicate records
    df = df.drop_duplicates()
    report["duplicates_removed"] = initial_rows - len(df)

    # 2. Standardize column names based on mapping
    name_mappings = {
        "accident_id": "Accident_ID",
        "date": "Date",
        "time": "Time",
        "location": "Location",
        "city": "City",
        "road_type": "Road_Type",
        "weather": "Weather",
        "vehicles_involved": "Vehicles_Involved",
        "accident_severity": "Accident_Severity",
        "casualties": "Casualties",
        "latitude": "Latitude",
        "longitude": "Longitude",
        "vehicle_type": "Primary_Vehicle_Type"
    }

    rename_dict = {}
    for standard_key, actual_col in col_map.items():
        if actual_col and actual_col in df.columns:
            target_name = name_mappings.get(standard_key, standard_key.title().replace("_", " "))
            rename_dict[actual_col] = target_name

    df = df.rename(columns=rename_dict)

    # 3. Handle Datetime
    if "Date" in df.columns:
        df["Date_Raw"] = df["Date"]
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
        df["Year"] = df["Date"].dt.year
        df["Month"] = df["Date"].dt.month
        df["Month_Name"] = df["Date"].dt.strftime("%b")
        df["Day"] = df["Date"].dt.day
        df["Day_Of_Week"] = df["Date"].dt.day_name()
        df["Is_Weekend"] = df["Date"].dt.dayofweek.isin([5, 6])
        report["derived_columns"].extend(["Year", "Month", "Month_Name", "Day_Of_Week", "Is_Weekend"])

    # 4. Handle Time and Hour extraction
    if "Time" in df.columns:
        time_series = df["Time"].astype(str).str.strip()
        def extract_hour(val):
            try:
                if ":" in val:
                    return int(val.split(":")[0]) % 24
                return int(float(val)) % 24
            except Exception:
                return np.nan

        df["Hour"] = time_series.apply(extract_hour)
        if df["Hour"].isna().all() and "Date" in df.columns and pd.api.types.is_datetime64_any_dtype(df["Date"]):
            df["Hour"] = df["Date"].dt.hour
        report["derived_columns"].append("Hour")
    elif "Date" in df.columns and pd.api.types.is_datetime64_any_dtype(df["Date"]):
        df["Hour"] = df["Date"].dt.hour
        report["derived_columns"].append("Hour")

    # Time slot
    if "Hour" in df.columns:
        def categorize_slot(h):
            if pd.isna(h):
                return "Unknown"
            if 6 <= h < 11:
                return "Morning Peak (6-11)"
            elif 11 <= h < 16:
                return "Mid-Day (11-16)"
            elif 16 <= h < 21:
                return "Evening Peak (16-21)"
            else:
                return "Night / Early Morning (21-6)"
        df["Time_Slot"] = df["Hour"].apply(categorize_slot)
        report["derived_columns"].append("Time_Slot")

    # 5. Clean & Impute Numerical Columns
    num_cols = ["Vehicles_Involved", "Casualties"]
    for col in num_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
            missing_count = int(df[col].isna().sum())
            if missing_count > 0:
                df[col] = df[col].fillna(1 if col == "Vehicles_Involved" else 0)
                report["missing_imputed"][col] = f"{missing_count} missing filled with default"

    # Coordinates
    for coord in ["Latitude", "Longitude"]:
        if coord in df.columns:
            df[coord] = pd.to_numeric(df[coord], errors="coerce")

    # 6. Normalize Categorical Columns and Standardize Severity
    if "Accident_Severity" in df.columns:
        df["Accident_Severity"] = df["Accident_Severity"].astype(str).str.strip().str.title()
        severity_map = {
            "Fatal": "Fatal", "Fatalities": "Fatal", "High": "Fatal", "Severe": "Serious",
            "Serious": "Serious", "Medium": "Serious", "Major": "Serious",
            "Slight": "Slight", "Minor": "Slight", "Low": "Slight"
        }
        df["Accident_Severity"] = df["Accident_Severity"].map(lambda x: severity_map.get(x, x.title()))

    cat_cols = ["City", "Location", "Road_Type", "Weather", "Primary_Vehicle_Type"]
    for col in cat_cols:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip().str.title()
            df[col] = df[col].replace({"Nan": "Unknown", "None": "Unknown", "": "Unknown"})

    report["final_rows"] = len(df)
    return df, report
