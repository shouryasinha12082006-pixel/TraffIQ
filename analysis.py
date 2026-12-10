"""
Statistical and Analytical Engine Module
========================================
Calculates descriptive statistics (mean, median, mode, variance, std, min, max),
computes dynamic KPIs, aggregations, correlation matrices, and aggregated traffic-accident
cross-comparisons with rigorous statistical interpretation.
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, Optional, Tuple, List

DAY_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

def calculate_kpis(df_traffic: Optional[pd.DataFrame], df_accidents: Optional[pd.DataFrame]) -> Dict[str, Any]:
    """
    Computes overarching Key Performance Indicators (KPIs) dynamically
    from the current filtered traffic and accident dataframes.
    """
    kpis = {
        "total_accidents": "N/A",
        "total_casualties": "N/A",
        "total_vehicles_involved": "N/A",
        "avg_traffic_density": "N/A",
        "avg_vehicle_speed": "N/A",
        "most_accident_location": "N/A",
        "peak_accident_hour": "N/A"
    }

    if df_accidents is not None and not df_accidents.empty:
        kpis["total_accidents"] = int(len(df_accidents))
        
        if "Casualties" in df_accidents.columns:
            kpis["total_casualties"] = int(df_accidents["Casualties"].sum())
            
        if "Vehicles_Involved" in df_accidents.columns:
            kpis["total_vehicles_involved"] = int(df_accidents["Vehicles_Involved"].sum())
            
        if "Location" in df_accidents.columns and not df_accidents["Location"].dropna().empty:
            loc_counts = df_accidents["Location"].value_counts()
            if not loc_counts.empty:
                kpis["most_accident_location"] = f"{loc_counts.index[0]} ({loc_counts.iloc[0]})"
                
        if "Hour" in df_accidents.columns and not df_accidents["Hour"].dropna().empty:
            hour_counts = df_accidents["Hour"].value_counts()
            if not hour_counts.empty:
                peak_h = int(hour_counts.index[0])
                kpis["peak_accident_hour"] = f"{peak_h:02d}:00 - {((peak_h+1)%24):02d}:00"

    if df_traffic is not None and not df_traffic.empty:
        if "Traffic_Density" in df_traffic.columns and not df_traffic["Traffic_Density"].dropna().empty:
            kpis["avg_traffic_density"] = f"{df_traffic['Traffic_Density'].mean():.1f} veh/km"
            
        if "Average_Speed" in df_traffic.columns and not df_traffic["Average_Speed"].dropna().empty:
            kpis["avg_vehicle_speed"] = f"{df_traffic['Average_Speed'].mean():.1f} km/h"

    return kpis


def compute_descriptive_stats(df: pd.DataFrame, columns: Optional[List[str]] = None) -> pd.DataFrame:
    """
    Computes rigorous statistical measures for numerical columns:
    Mean, Median, Mode, Variance, Standard Deviation, Min, Max, Skewness.
    """
    if df is None or df.empty:
        return pd.DataFrame()

    if columns is None:
        numerical_df = df.select_dtypes(include=[np.number])
    else:
        valid_cols = [c for c in columns if c in df.columns and pd.api.types.is_numeric_dtype(df[c])]
        numerical_df = df[valid_cols]

    # Exclude IDs and pure coordinates from generic stats unless requested
    cols_to_skip = ["Accident_ID", "Record_ID", "Year"]
    stat_cols = [c for c in numerical_df.columns if c not in cols_to_skip]

    if not stat_cols:
        return pd.DataFrame()

    results = []
    for col in stat_cols:
        series = df[col].dropna()
        if series.empty:
            continue

        mean_val = series.mean()
        median_val = series.median()
        mode_series = series.mode()
        mode_val = mode_series.iloc[0] if not mode_series.empty else np.nan
        var_val = series.var()
        std_val = series.std()
        min_val = series.min()
        max_val = series.max()
        q25 = series.quantile(0.25)
        q75 = series.quantile(0.75)
        iqr = q75 - q25

        results.append({
            "Variable": col,
            "Count": len(series),
            "Mean": round(mean_val, 2),
            "Median": round(median_val, 2),
            "Mode": round(mode_val, 2) if not pd.isna(mode_val) else "N/A",
            "Variance": round(var_val, 2) if not pd.isna(var_val) else 0.0,
            "Std Dev": round(std_val, 2) if not pd.isna(std_val) else 0.0,
            "Min": round(min_val, 2),
            "25% (Q1)": round(q25, 2),
            "75% (Q3)": round(q75, 2),
            "IQR": round(iqr, 2),
            "Max": round(max_val, 2)
        })

    return pd.DataFrame(results)


def compute_correlation_matrix(df: pd.DataFrame) -> Tuple[Optional[pd.DataFrame], Optional[str]]:
    """
    Computes Pearson correlation matrix for numerical features.
    """
    if df is None or df.empty:
        return None, "Dataset is empty."

    num_df = df.select_dtypes(include=[np.number])
    cols_to_drop = [c for c in ["Year", "Record_ID", "Accident_ID", "Latitude", "Longitude"] if c in num_df.columns]
    num_df = num_df.drop(columns=cols_to_drop, errors="ignore")

    if num_df.shape[1] < 2:
        return None, "Need at least 2 numerical columns to calculate correlation."

    corr_matrix = num_df.corr(method="pearson").round(3)
    return corr_matrix, None


def generate_automated_summary(df_traffic: Optional[pd.DataFrame], df_accidents: Optional[pd.DataFrame]) -> str:
    """
    Generates a natural-language statistical interpretation summary based on active data.
    """
    summary_parts = []
    
    # Accident analysis narrative
    if df_accidents is not None and not df_accidents.empty:
        total_acc = len(df_accidents)
        summary_parts.append(f"The accident dataset records **{total_acc:,} incident(s)** across the active scope.")
        
        if "Accident_Severity" in df_accidents.columns:
            sev_counts = df_accidents["Accident_Severity"].value_counts(normalize=True) * 100
            top_sev = sev_counts.index[0]
            top_sev_pct = sev_counts.iloc[0]
            summary_parts.append(f"Severity distribution reveals that **{top_sev}** accounts for the majority at **{top_sev_pct:.1f}%**.")
            
        if "Hour" in df_accidents.columns:
            hourly = df_accidents["Hour"].value_counts()
            if not hourly.empty:
                peak_hr = hourly.index[0]
                summary_parts.append(f"Temporal analysis identifies **{int(peak_hr):02d}:00 hrs** as the most critical accident peak.")
                
        if "Location" in df_accidents.columns:
            top_loc = df_accidents["Location"].value_counts()
            if not top_loc.empty:
                summary_parts.append(f"The highest collision concentration is at **{top_loc.index[0]}** with {top_loc.iloc[0]} recorded crashes.")
    else:
        summary_parts.append("No active road accident records match the current filter selection.")

    # Traffic analysis narrative
    if df_traffic is not None and not df_traffic.empty:
        if "Traffic_Density" in df_traffic.columns and "Average_Speed" in df_traffic.columns:
            avg_dens = df_traffic["Traffic_Density"].mean()
            avg_spd = df_traffic["Average_Speed"].mean()
            summary_parts.append(f"Traffic monitoring reflects an average density of **{avg_dens:.1f} veh/km** and an average vehicular speed of **{avg_spd:.1f} km/h**.")
            
            # Speed-density inverse relationship check
            corr = df_traffic[["Traffic_Density", "Average_Speed"]].corr().iloc[0, 1]
            if not pd.isna(corr):
                summary_parts.append(f"An inverse empirical correlation (*r* = **{corr:.2f}**) is observed between traffic density and vehicular speed.")
    else:
        summary_parts.append("No active traffic congestion records match the current filter selection.")

    return " ".join(summary_parts)


def get_traffic_hourly_profile(df: pd.DataFrame) -> pd.DataFrame:
    """Computes hourly traffic density and speed profile."""
    if df is None or df.empty or "Hour" not in df.columns or "Traffic_Density" not in df.columns:
        return pd.DataFrame()
    
    grouped = df.groupby("Hour").agg(
        Mean_Density=("Traffic_Density", "mean"),
        Median_Density=("Traffic_Density", "median"),
        Std_Density=("Traffic_Density", "std"),
        Avg_Speed=("Average_Speed", "mean") if "Average_Speed" in df.columns else ("Traffic_Density", "count")
    ).reset_index()
    return grouped.sort_values("Hour")


def get_traffic_day_profile(df: pd.DataFrame) -> pd.DataFrame:
    """Computes day of week traffic density profile."""
    if df is None or df.empty or "Day_Of_Week" not in df.columns or "Traffic_Density" not in df.columns:
        return pd.DataFrame()
    
    grouped = df.groupby("Day_Of_Week").agg(
        Mean_Density=("Traffic_Density", "mean"),
        Record_Count=("Traffic_Density", "count")
    ).reindex(DAY_ORDER).dropna().reset_index()
    return grouped


def get_traffic_heatmap_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Creates a 2D matrix of Day of Week x Hour for traffic density heatmap."""
    if df is None or df.empty or "Day_Of_Week" not in df.columns or "Hour" not in df.columns or "Traffic_Density" not in df.columns:
        return pd.DataFrame()

    pivot = df.pivot_table(index="Day_Of_Week", columns="Hour", values="Traffic_Density", aggfunc="mean")
    pivot = pivot.reindex([d for d in DAY_ORDER if d in pivot.index])
    return pivot


def get_accident_time_series(df: pd.DataFrame, freq: str = "D") -> pd.DataFrame:
    """Aggregates accidents by Date."""
    if df is None or df.empty or "Date" not in df.columns:
        return pd.DataFrame()

    clean_dates = df.dropna(subset=["Date"]).copy()
    if clean_dates.empty:
        return pd.DataFrame()

    clean_dates["Count"] = 1
    ts = clean_dates.set_index("Date").resample(freq)["Count"].sum().reset_index()
    return ts


def get_accident_hourly_profile(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregates accidents by hour of the day."""
    if df is None or df.empty or "Hour" not in df.columns:
        return pd.DataFrame()

    counts = df["Hour"].value_counts().reindex(range(24), fill_value=0).reset_index()
    counts.columns = ["Hour", "Accident_Count"]
    return counts.sort_values("Hour")


def get_accident_day_profile(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregates accidents by Day of Week."""
    if df is None or df.empty or "Day_Of_Week" not in df.columns:
        return pd.DataFrame()

    counts = df["Day_Of_Week"].value_counts().reindex(DAY_ORDER, fill_value=0).reset_index()
    counts.columns = ["Day_Of_Week", "Accident_Count"]
    return counts


def get_hotspot_ranking(df: pd.DataFrame, top_n: int = 10) -> pd.DataFrame:
    """Ranks top N accident locations with severity and casualty breakdowns."""
    if df is None or df.empty or "Location" not in df.columns:
        return pd.DataFrame()

    agg_dict = {"Accident_ID" if "Accident_ID" in df.columns else "Location": "count"}
    if "Casualties" in df.columns:
        agg_dict["Casualties"] = "sum"
    if "Vehicles_Involved" in df.columns:
        agg_dict["Vehicles_Involved"] = "sum"

    grouped = df.groupby("Location").agg(agg_dict).reset_index()
    grouped.rename(columns={list(agg_dict.keys())[0]: "Total_Accidents"}, inplace=True)
    grouped = grouped.sort_values(by="Total_Accidents", ascending=False).head(top_n)
    return grouped


def cross_analyze_traffic_and_accidents(df_traffic: pd.DataFrame, df_accidents: pd.DataFrame) -> Tuple[Optional[pd.DataFrame], Optional[float], str]:
    """
    Performs aggregated comparison between traffic density and accident frequency
    at the City/Location or Date level without fabricating micro-level links.
    Returns (aggregated_df, correlation_value, interpretation_text).
    """
    if df_traffic is None or df_accidents is None or df_traffic.empty or df_accidents.empty:
        return None, None, "Both traffic and accident datasets are required for cross-analysis."

    # Strategy 1: Match by Location if common locations exist
    if "Location" in df_traffic.columns and "Location" in df_accidents.columns:
        common_locs = set(df_traffic["Location"].dropna()).intersection(set(df_accidents["Location"].dropna()))
        if len(common_locs) >= 3:
            trf_agg = df_traffic[df_traffic["Location"].isin(common_locs)].groupby("Location").agg(
                Avg_Traffic_Density=("Traffic_Density", "mean") if "Traffic_Density" in df_traffic.columns else ("Location", "count"),
                Avg_Speed=("Average_Speed", "mean") if "Average_Speed" in df_traffic.columns else ("Location", "count")
            ).reset_index()

            acc_agg = df_accidents[df_accidents["Location"].isin(common_locs)].groupby("Location").agg(
                Total_Accidents=("Location", "count"),
                Total_Casualties=("Casualties", "sum") if "Casualties" in df_accidents.columns else ("Location", "count")
            ).reset_index()

            merged = pd.merge(trf_agg, acc_agg, on="Location")
            if len(merged) >= 3 and "Avg_Traffic_Density" in merged.columns:
                corr = merged["Avg_Traffic_Density"].corr(merged["Total_Accidents"])
                explanation = (
                    f"Aggregated across {len(merged)} common corridor locations, the correlation between average traffic density "
                    f"and accident frequency is r = {corr:.2f}. "
                    "**Crucial Statistical Note:** Correlation does not imply causation. High traffic density often increases exposure time and friction, "
                    "but crashes may also be influenced by junction geometry, driver behavior, signal compliance, or weather."
                )
                return merged, corr, explanation

    # Strategy 2: Match by Date if common dates exist
    if "Date" in df_traffic.columns and "Date" in df_accidents.columns:
        trf_dates = df_traffic.dropna(subset=["Date"]).copy()
        acc_dates = df_accidents.dropna(subset=["Date"]).copy()
        common_dates = set(trf_dates["Date"].dt.date).intersection(set(acc_dates["Date"].dt.date))
        
        if len(common_dates) >= 5:
            trf_dates["Date_Only"] = trf_dates["Date"].dt.date
            acc_dates["Date_Only"] = acc_dates["Date"].dt.date
            
            t_grp = trf_dates[trf_dates["Date_Only"].isin(common_dates)].groupby("Date_Only")["Traffic_Density"].mean().reset_index()
            a_grp = acc_dates[acc_dates["Date_Only"].isin(common_dates)].groupby("Date_Only")["Date"].count().reset_index()
            a_grp.columns = ["Date_Only", "Total_Accidents"]
            
            merged = pd.merge(t_grp, a_grp, on="Date_Only")
            corr = merged["Traffic_Density"].corr(merged["Total_Accidents"])
            explanation = (
                f"Aggregated across {len(merged)} concurrent observation dates, daily traffic density and daily accident count "
                f"exhibit a Pearson correlation of r = {corr:.2f}. "
                "**Crucial Statistical Note:** Correlation does not establish a causal relationship. Confounding variables such as peak rain days "
                "or holiday rush can elevate both congestion and risk simultaneously."
            )
            return merged, corr, explanation

    return None, None, "No sufficiently overlapping locations or observation dates found to compute a rigorous aggregated comparison."


def compute_key_analytical_insights(df_traffic: Optional[pd.DataFrame], df_accidents: Optional[pd.DataFrame]) -> List[Dict[str, str]]:
    """
    Computes dynamic, structured analytical observations from the filtered datasets.
    Does not use hardcoded observations.
    """
    insights = []

    # 1. Peak Accident Hour
    if df_accidents is not None and not df_accidents.empty and "Hour" in df_accidents.columns:
        hour_counts = df_accidents["Hour"].dropna().value_counts()
        if not hour_counts.empty:
            peak_h = int(hour_counts.index[0])
            peak_cnt = int(hour_counts.iloc[0])
            pct = (peak_cnt / len(df_accidents)) * 100
            insights.append({
                "title": "Peak Collision Window",
                "tag": "Temporal Pattern",
                "risk_level": "Critical Risk" if pct >= 15 else "High Risk",
                "highlight": f"{peak_h:02d}:00 – {((peak_h + 1) % 24):02d}:00 Hrs",
                "description": f"Accounts for {peak_cnt} recorded incidents ({pct:.1f}% of total accidents in active scope). Elevated vigilance required during this interval."
            })

    # 2. Most Accident-Prone Corridor / Blackspot
    if df_accidents is not None and not df_accidents.empty and "Location" in df_accidents.columns:
        loc_counts = df_accidents["Location"].dropna().value_counts()
        if not loc_counts.empty:
            top_loc = loc_counts.index[0]
            top_cnt = int(loc_counts.iloc[0])
            loc_pct = (top_cnt / len(df_accidents)) * 100
            
            # Casualties at this spot
            cas_text = ""
            if "Casualties" in df_accidents.columns:
                sub_cas = df_accidents[df_accidents["Location"] == top_loc]["Casualties"].sum()
                cas_text = f" resulting in {int(sub_cas)} casualties"
                
            insights.append({
                "title": "Highest Risk Blackspot",
                "tag": "Spatial Hotspot",
                "risk_level": "Critical Risk",
                "highlight": f"{top_loc}",
                "description": f"Identified as the highest collision corridor with {top_cnt} collisions ({loc_pct:.1f}% share){cas_text}."
            })

    # 3. Highest Traffic Density Corridor
    if df_traffic is not None and not df_traffic.empty and "Location" in df_traffic.columns and "Traffic_Density" in df_traffic.columns:
        density_by_loc = df_traffic.groupby("Location")["Traffic_Density"].mean().sort_values(ascending=False)
        if not density_by_loc.empty:
            max_loc = density_by_loc.index[0]
            max_dens = density_by_loc.iloc[0]
            
            spd_text = ""
            if "Average_Speed" in df_traffic.columns:
                avg_spd = df_traffic[df_traffic["Location"] == max_loc]["Average_Speed"].mean()
                spd_text = f", while mean speed drops to {avg_spd:.1f} km/h"
                
            insights.append({
                "title": "Peak Congestion Bottleneck",
                "tag": "Traffic Flow",
                "risk_level": "High Risk" if max_dens >= 70 else "Moderate Risk",
                "highlight": f"{max_loc}",
                "description": f"Recorded the highest mean vehicular density at {max_dens:.1f} veh/km{spd_text}."
            })

    # 4. Traffic Density vs Speed Correlation
    if df_traffic is not None and not df_traffic.empty and "Traffic_Density" in df_traffic.columns and "Average_Speed" in df_traffic.columns:
        valid_pairs = df_traffic[["Traffic_Density", "Average_Speed"]].dropna()
        if len(valid_pairs) >= 5:
            corr = valid_pairs["Traffic_Density"].corr(valid_pairs["Average_Speed"])
            if not pd.isna(corr):
                desc_rel = "strong inverse" if corr < -0.5 else ("moderate inverse" if corr < 0 else "weak")
                insights.append({
                    "title": "Density-Velocity Relationship",
                    "tag": "Statistical Correlation",
                    "risk_level": "Moderate Risk",
                    "highlight": f"r = {corr:.2f}",
                    "description": f"Empirical data reflects a {desc_rel} correlation. Increased volume directly suppresses traffic throughput velocity."
                })

    # 5. Severity Distribution Profile
    if df_accidents is not None and not df_accidents.empty and "Accident_Severity" in df_accidents.columns:
        sev_counts = df_accidents["Accident_Severity"].value_counts(normalize=True) * 100
        fatal_pct = sev_counts.get("Fatal", 0.0)
        serious_pct = sev_counts.get("Serious", 0.0)
        slight_pct = sev_counts.get("Slight", 0.0)
        
        severe_combined = fatal_pct + serious_pct
        insights.append({
            "title": "Severity Risk Breakdown",
            "tag": "Injury Impact",
            "risk_level": "Critical Risk" if fatal_pct > 15 else ("High Risk" if severe_combined > 35 else "Moderate Risk"),
            "highlight": f"{fatal_pct:.1f}% Fatal | {serious_pct:.1f}% Serious",
            "description": f"Minor incidents represent {slight_pct:.1f}%, while major and fatal events constitute {severe_combined:.1f}% of all reported collisions."
        })

    # 6. Weather Risk Factor
    if df_accidents is not None and not df_accidents.empty and "Weather" in df_accidents.columns:
        w_counts = df_accidents["Weather"].dropna().value_counts()
        # Look for adverse weather crashes
        adverse = [w for w in ["Rainy", "Foggy", "Thunderstorm", "Snow"] if w in w_counts]
        if adverse:
            top_adverse = max(adverse, key=lambda x: w_counts.get(x, 0))
            adv_cnt = int(w_counts[top_adverse])
            adv_pct = (adv_cnt / len(df_accidents)) * 100
            insights.append({
                "title": "Adverse Weather Impact",
                "tag": "Environmental Risk",
                "risk_level": "High Risk",
                "highlight": f"{top_adverse} Conditions",
                "description": f"{adv_cnt} collisions ({adv_pct:.1f}%) occurred during {top_adverse.lower()} weather, impairing roadway traction and visibility."
            })

    return insights
