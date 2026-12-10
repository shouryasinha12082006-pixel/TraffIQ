"""
Synthetic Demonstration Data Generator
======================================
This script generates realistic, SYNTHETIC demonstration datasets for the
'Traffic Congestion and Road Accident Analysis Dashboard'.

IMPORTANT NOTE:
All generated data is strictly synthetic simulation data intended exclusively
for academic demonstration and university course projects. It does NOT represent
real-world police or transport department accident statistics.
"""

import random
from datetime import datetime, timedelta
import pandas as pd
import numpy as np

def generate_datasets(traffic_rows=2500, accident_rows=1200, random_seed=42):
    random.seed(random_seed)
    np.random.seed(random_seed)

    cities = ["Metropolis", "TechCity", "Greenfield", "Riverdale", "Oceanview"]
    
    locations_by_city = {
        "Metropolis": ["Central Ring Road", "MG Boulevard", "North Expressway", "Old Market Junction", "Airport Flyover", "Cyber Highway"],
        "TechCity": ["Silicon Corridor", "Tech Park Junction", "Outer Ring Road", "Metro Station Circle", "East Avenue", "Innovation Highway"],
        "Greenfield": ["Grand Trunk Road", "Railway Station Road", "South Bypass", "Heritage Circle", "Main Market Crossing"],
        "Riverdale": ["Riverfront Way", "University Crossing", "Bridge Approach Road", "Industrial Estate Road"],
        "Oceanview": ["Coastal Highway", "Harbor Expressway", "Marina Boulevard", "Lighthouse Junction"]
    }
    
    road_types = ["Highway", "Arterial Road", "Expressway", "Flyover", "Local Urban Road", "Ring Road"]
    weather_types = ["Clear", "Rainy", "Foggy", "Overcast", "Thunderstorm"]
    weather_weights = [0.55, 0.20, 0.10, 0.12, 0.03]
    
    start_date = datetime(2024, 1, 1)
    date_range_days = 90  # 3 months of data

    # -------------------------------------------------------------
    # 1. GENERATE SYNTHETIC TRAFFIC CONGESTION DATASET (Dataset A)
    # -------------------------------------------------------------
    traffic_records = []
    for i in range(traffic_rows):
        city = random.choice(cities)
        location = random.choice(locations_by_city[city])
        road_type = random.choice(road_types)
        
        # Diurnal distribution: peak hours at 8-10 AM and 17-20 PM
        day_offset = random.randint(0, date_range_days)
        record_date = (start_date + timedelta(days=day_offset)).strftime("%Y-%m-%d")
        
        hour_weights = [
            1, 1, 1, 1, 2, 4, 7, 12, 18, 16, 11, 9, 8, 8, 9, 10, 14, 19, 20, 16, 11, 7, 4, 2
        ]
        hour = random.choices(range(24), weights=hour_weights)[0]
        minute = random.randint(0, 59)
        second = random.randint(0, 59)
        record_time = f"{hour:02d}:{minute:02d}:{second:02d}"
        
        weather = random.choices(weather_types, weights=weather_weights)[0]
        
        # Traffic density logic (peak hours + rain = higher density)
        is_peak = (8 <= hour <= 10) or (17 <= hour <= 20)
        base_density = np.random.normal(70, 12) if is_peak else np.random.normal(35, 10)
        if weather in ["Rainy", "Thunderstorm", "Foggy"]:
            base_density += np.random.uniform(10, 20)
            
        density = float(np.clip(base_density, 10.0, 100.0))
        
        # Speed inversely correlated with density
        base_speed = 90 - (density * 0.7) + np.random.normal(0, 5)
        if road_type == "Expressway":
            base_speed += 15
        elif road_type == "Local Urban Road":
            base_speed -= 15
        speed = float(np.clip(base_speed, 8.0, 110.0))
        
        # Vehicle count roughly proportional to density
        vehicle_count = int(np.clip(density * 1.8 + np.random.normal(0, 15), 10, 250))
        
        traffic_records.append({
            "Record_ID": f"TRF-{i+1:06d}",
            "Date": record_date,
            "Time": record_time,
            "City": city,
            "Location": location,
            "Road_Type": road_type,
            "Weather": weather,
            "Traffic_Density": round(density, 2),
            "Average_Speed": round(speed, 2),
            "Vehicle_Count": vehicle_count,
            "Congestion_Level": "High" if density >= 65 else ("Moderate" if density >= 40 else "Low"),
            "Data_Source": "Synthetic Demonstration Data"
        })
        
    df_traffic = pd.DataFrame(traffic_records)

    # -------------------------------------------------------------
    # 2. GENERATE SYNTHETIC ROAD ACCIDENT DATASET (Dataset B)
    # -------------------------------------------------------------
    # City center coordinates for realistic geo-visualization
    city_coords = {
        "Metropolis": (28.6139, 77.2090),
        "TechCity": (12.9716, 77.5946),
        "Greenfield": (19.0760, 72.8777),
        "Riverdale": (22.5726, 88.3639),
        "Oceanview": (13.0827, 80.2707)
    }
    
    vehicle_types = ["Two-Wheeler", "Four-Wheeler / Car", "Bus", "Heavy Truck", "Commercial Auto"]
    vehicle_weights = [0.42, 0.32, 0.08, 0.10, 0.08]
    severity_types = ["Slight", "Serious", "Fatal"]
    severity_weights = [0.65, 0.25, 0.10]
    
    accident_records = []
    for j in range(accident_rows):
        city = random.choice(cities)
        location = random.choice(locations_by_city[city])
        road_type = random.choice(road_types)
        
        # Accidents peak late night (reckless driving) and evening rush hours
        day_offset = random.randint(0, date_range_days)
        record_date = (start_date + timedelta(days=day_offset)).strftime("%Y-%m-%d")
        
        acc_hour_weights = [
            4, 4, 3, 2, 2, 3, 5, 8, 12, 10, 8, 7, 7, 7, 8, 10, 14, 18, 19, 15, 12, 10, 8, 6
        ]
        hour = random.choices(range(24), weights=acc_hour_weights)[0]
        minute = random.randint(0, 59)
        second = random.randint(0, 59)
        record_time = f"{hour:02d}:{minute:02d}:{second:02d}"
        
        weather = random.choices(weather_types, weights=weather_weights)[0]
        primary_vehicle = random.choices(vehicle_types, weights=vehicle_weights)[0]
        
        # Number of vehicles involved
        vehicles_involved = random.choices([1, 2, 3, 4], weights=[0.25, 0.60, 0.12, 0.03])[0]
        
        # Severity weights shift worse if adverse weather or heavy vehicles or late night
        sev_w = list(severity_weights)
        if weather in ["Rainy", "Thunderstorm", "Foggy"]:
            sev_w = [0.50, 0.33, 0.17]
        if primary_vehicle in ["Heavy Truck", "Bus"]:
            sev_w[1] += 0.05
            sev_w[2] += 0.05
            sev_w[0] -= 0.10
        severity = random.choices(severity_types, weights=sev_w)[0]
        
        # Casualties based on severity
        if severity == "Fatal":
            casualties = random.choices([1, 2, 3, 4], weights=[0.65, 0.22, 0.09, 0.04])[0]
        elif severity == "Serious":
            casualties = random.choices([1, 2, 3], weights=[0.70, 0.22, 0.08])[0]
        else:
            casualties = random.choices([0, 1, 2], weights=[0.45, 0.45, 0.10])[0]
            
        # Realistic coordinate jitter around city center
        lat_base, lon_base = city_coords[city]
        lat = round(lat_base + np.random.normal(0, 0.045), 6)
        lon = round(lon_base + np.random.normal(0, 0.045), 6)
        
        accident_records.append({
            "Accident_ID": f"ACC-{j+1:06d}",
            "Date": record_date,
            "Time": record_time,
            "City": city,
            "Location": location,
            "Road_Type": road_type,
            "Weather": weather,
            "Primary_Vehicle_Type": primary_vehicle,
            "Vehicles_Involved": vehicles_involved,
            "Accident_Severity": severity,
            "Casualties": casualties,
            "Latitude": lat,
            "Longitude": lon,
            "Data_Source": "Synthetic Demonstration Data"
        })
        
    df_accident = pd.DataFrame(accident_records)
    
    return df_traffic, df_accident

if __name__ == "__main__":
    import os
    os.makedirs("data", exist_ok=True)
    df_trf, df_acc = generate_datasets()
    df_trf.to_csv("data/sample_traffic_data.csv", index=False)
    df_acc.to_csv("data/sample_accident_data.csv", index=False)
    print(f"Successfully generated {len(df_trf)} traffic rows and {len(df_acc)} accident rows.")
