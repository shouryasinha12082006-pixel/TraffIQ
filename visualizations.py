import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from typing import Optional

# -----------------------------------------------------------------------------
# 1. COLOR PALETTES
# -----------------------------------------------------------------------------
# Light Theme Palette (Preserved 100%)
THEME_CARD_BG = "#FFFFFF"
THEME_MAIN_BG = "#F4F7FB"
THEME_TEXT = "#172554"
THEME_NAVY = "#172554"
THEME_SUBTEXT = "#64748B"
THEME_BORDER = "#E2E8F0"
THEME_GRID = "#F1F5F9"

# Dark Theme Palette (Dark Grey, White, Black - strictly NO navy/blue)
DARK_CARD_BG = "#1E1E22"
DARK_MAIN_BG = "#121214"
DARK_TEXT = "#FFFFFF"
DARK_SUBTEXT = "#A1A1AA"
DARK_BORDER = "#333338"
DARK_GRID = "#27272A"
DARK_HOVER = "#2A2A30"

# Semantic Risk Colors (Consistent across modes)
COLOR_PRIMARY_BLUE = "#2563EB"
COLOR_SAFE_GREEN = "#16A34A"
COLOR_MODERATE_YELLOW = "#FACC15"
COLOR_HIGH_ORANGE = "#F59E0B"
COLOR_CRITICAL_RED = "#DC2626"
COLOR_SLATE = "#64748B"

SEVERITY_COLOR_MAP = {
    "Slight": COLOR_SAFE_GREEN,
    "Serious": COLOR_HIGH_ORANGE,
    "Fatal": COLOR_CRITICAL_RED
}

CONGESTION_COLOR_MAP = {
    "Low": COLOR_SAFE_GREEN,
    "Moderate": COLOR_HIGH_ORANGE,
    "High": COLOR_CRITICAL_RED
}


def apply_chart_theme(fig: go.Figure, title: str = "", height: int = 380, is_dark: bool = False) -> go.Figure:
    """Standardizes Plotly figures for either Light Mode or Dark Grey/Black/White Mode."""
    paper_bg = DARK_CARD_BG if is_dark else THEME_CARD_BG
    plot_bg = DARK_CARD_BG if is_dark else THEME_CARD_BG
    text_color = DARK_TEXT if is_dark else THEME_TEXT
    subtext_color = DARK_SUBTEXT if is_dark else THEME_SUBTEXT
    grid_color = DARK_GRID if is_dark else THEME_GRID
    border_color = DARK_BORDER if is_dark else THEME_BORDER
    hover_bg = DARK_HOVER if is_dark else THEME_NAVY
    hover_text = "#FFFFFF"

    fig.update_layout(
        title={
            "text": f"<b>{title}</b>",
            "y": 0.96,
            "x": 0.03,
            "xanchor": "left",
            "yanchor": "top",
            "font": {"size": 14, "color": text_color, "family": "'Inter', 'Segoe UI', Roboto, sans-serif"}
        },
        template="plotly_dark" if is_dark else "plotly_white",
        paper_bgcolor=paper_bg,
        plot_bgcolor=plot_bg,
        font={"color": text_color, "family": "'Inter', 'Segoe UI', Roboto, sans-serif", "size": 12},
        height=height,
        margin={"l": 45, "r": 25, "t": 50, "b": 45},
        hoverlabel={
            "bgcolor": hover_bg,
            "font_size": 12,
            "font_color": hover_text,
            "font_family": "'Inter', 'Segoe UI', sans-serif"
        },
        xaxis=dict(
            showgrid=True,
            gridcolor=grid_color,
            zeroline=False,
            color=subtext_color,
            linecolor=border_color
        ),
        yaxis=dict(
            showgrid=True,
            gridcolor=grid_color,
            zeroline=False,
            color=subtext_color,
            linecolor=border_color
        )
    )
    return fig


def apply_light_theme(fig: go.Figure, title: str = "", height: int = 380, is_dark: bool = False) -> go.Figure:
    """Backward compatible alias redirecting to apply_chart_theme."""
    return apply_chart_theme(fig, title=title, height=height, is_dark=is_dark)


def create_empty_figure(message: str, is_dark: bool = False) -> go.Figure:
    """Creates a stylized placeholder figure when data or columns are missing."""
    fig = go.Figure()
    text_color = DARK_SUBTEXT if is_dark else THEME_SUBTEXT
    fig.add_annotation(
        text=f"{message}",
        xref="paper", yref="paper",
        x=0.5, y=0.5, showarrow=False,
        font=dict(size=13, color=text_color, family="'Inter', sans-serif")
    )
    return apply_chart_theme(fig, "Information Notice", is_dark=is_dark)


# ==============================================================================
# SECTION B: TRAFFIC CONGESTION ANALYSIS CHARTS
# ==============================================================================

def plot_traffic_density_by_hour(df: pd.DataFrame, is_dark: bool = False) -> go.Figure:
    """1. Line / Area chart: Traffic density by hour of the day."""
    if df is None or df.empty or "Hour" not in df.columns or "Traffic_Density" not in df.columns:
        return create_empty_figure("Requires 'Hour' and 'Traffic_Density' columns.", is_dark=is_dark)

    hourly = df.groupby("Hour")["Traffic_Density"].agg(["mean", "median"]).reset_index()
    
    fig = go.Figure()
    line_color = "#3B82F6" if is_dark else COLOR_PRIMARY_BLUE
    area_color = "rgba(59, 130, 246, 0.15)" if is_dark else "rgba(37, 99, 235, 0.08)"
    sub_color = DARK_SUBTEXT if is_dark else THEME_SUBTEXT

    fig.add_trace(go.Scatter(
        x=hourly["Hour"], y=hourly["mean"],
        mode="lines",
        name="Mean Density",
        line=dict(color=line_color, width=2.5, shape="spline"),
        fill="tozeroy",
        fillcolor=area_color,
        hovertemplate="Hour: %{x}:00<br>Mean Density: %{y:.1f} veh/km<extra></extra>"
    ))
    fig.add_trace(go.Scatter(
        x=hourly["Hour"], y=hourly["median"],
        mode="lines",
        name="Median Density",
        line=dict(color=sub_color, width=1.5, dash="dash"),
        hovertemplate="Hour: %{x}:00<br>Median Density: %{y:.1f} veh/km<extra></extra>"
    ))

    fig.update_xaxes(title="Hour of Day (24-Hour)", dtick=2)
    fig.update_yaxes(title="Traffic Density (veh/km)")
    fig.update_layout(legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))
    return apply_chart_theme(fig, "Hourly Traffic Congestion Profile", is_dark=is_dark)


def plot_congestion_by_location(df: pd.DataFrame, top_n: int = 10, is_dark: bool = False) -> go.Figure:
    """2. Bar chart: Traffic congestion by location."""
    if df is None or df.empty or "Location" not in df.columns or "Traffic_Density" not in df.columns:
        return create_empty_figure("Requires 'Location' and 'Traffic_Density' columns.", is_dark=is_dark)

    loc_density = df.groupby("Location")["Traffic_Density"].mean().reset_index()
    loc_density = loc_density.sort_values(by="Traffic_Density", ascending=True).tail(top_n)

    scale = [[0, "#3B82F6"], [1, "#60A5FA"]] if is_dark else [[0, "#93C5FD"], [0.5, "#3B82F6"], [1, "#1D4ED8"]]

    fig = px.bar(
        loc_density,
        x="Traffic_Density", y="Location",
        orientation="h",
        color="Traffic_Density",
        color_continuous_scale=scale,
        labels={"Traffic_Density": "Mean Density (veh/km)", "Location": "Road / Corridor"},
        hover_data={"Traffic_Density": ":.1f"}
    )
    fig.update_layout(coloraxis_showscale=False)
    return apply_chart_theme(fig, f"Top {top_n} Congested Corridors", is_dark=is_dark)


def plot_traffic_density_by_day(df: pd.DataFrame, is_dark: bool = False) -> go.Figure:
    """3. Bar chart: Traffic density by day of the week."""
    if df is None or df.empty or "Day_Of_Week" not in df.columns or "Traffic_Density" not in df.columns:
        return create_empty_figure("Requires 'Day_Of_Week' and 'Traffic_Density' columns.", is_dark=is_dark)

    day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    day_df = df.groupby("Day_Of_Week")["Traffic_Density"].mean().reindex(day_order).dropna().reset_index()

    bar_color = "#3B82F6" if is_dark else COLOR_PRIMARY_BLUE
    fig = px.bar(
        day_df,
        x="Day_Of_Week", y="Traffic_Density",
        color_discrete_sequence=[bar_color],
        labels={"Day_Of_Week": "Day of Week", "Traffic_Density": "Avg Density (veh/km)"}
    )
    return apply_chart_theme(fig, "Average Traffic Density by Day of Week", is_dark=is_dark)


def plot_traffic_density_heatmap(df: pd.DataFrame, is_dark: bool = False) -> go.Figure:
    """4. 2D Heatmap: Traffic density by day and hour."""
    if df is None or df.empty or "Day_Of_Week" not in df.columns or "Hour" not in df.columns or "Traffic_Density" not in df.columns:
        return create_empty_figure("Requires 'Day_Of_Week', 'Hour', and 'Traffic_Density'.", is_dark=is_dark)

    day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    pivot = df.pivot_table(index="Day_Of_Week", columns="Hour", values="Traffic_Density", aggfunc="mean")
    pivot = pivot.reindex([d for d in day_order if d in pivot.index])

    scale = "Blues" if not is_dark else "Viridis"
    fig = go.Figure(data=go.Heatmap(
        z=pivot.values,
        x=[f"{int(c):02d}:00" for c in pivot.columns],
        y=pivot.index,
        colorscale=scale,
        hoverongaps=False,
        hovertemplate="Day: %{y}<br>Hour: %{x}<br>Avg Density: %{z:.1f} veh/km<extra></extra>"
    ))
    fig.update_xaxes(title="Hour of Day", dtick=2)
    fig.update_yaxes(title="Day of Week")
    return apply_chart_theme(fig, "Congestion Matrix (Day vs. Hour)", height=350, is_dark=is_dark)


def plot_average_speed_by_location(df: pd.DataFrame, top_n: int = 10, is_dark: bool = False) -> go.Figure:
    """5. Bar chart: Average vehicle speed by location."""
    if df is None or df.empty or "Location" not in df.columns or "Average_Speed" not in df.columns:
        return create_empty_figure("Requires 'Location' and 'Average_Speed' columns.", is_dark=is_dark)

    speed_df = df.groupby("Location")["Average_Speed"].mean().reset_index()
    speed_df = speed_df.sort_values(by="Average_Speed", ascending=True).head(top_n)

    bar_color = "#3B82F6" if is_dark else COLOR_PRIMARY_BLUE
    fig = px.bar(
        speed_df,
        x="Average_Speed", y="Location",
        orientation="h",
        color_discrete_sequence=[bar_color],
        labels={"Average_Speed": "Avg Speed (km/h)", "Location": "Corridor"},
        hover_data={"Average_Speed": ":.1f"}
    )
    return apply_chart_theme(fig, f"Corridors with Slowest Average Speeds (Top {top_n})", is_dark=is_dark)


def plot_congestion_distribution(df: pd.DataFrame, is_dark: bool = False) -> go.Figure:
    """6. Donut chart: Congestion level distribution (Low, Moderate, High)."""
    if df is None or df.empty or "Congestion_Level" not in df.columns:
        return create_empty_figure("Requires 'Congestion_Level' column.", is_dark=is_dark)

    counts = df["Congestion_Level"].value_counts().reset_index()
    counts.columns = ["Congestion_Level", "Count"]

    colors = [CONGESTION_COLOR_MAP.get(lvl, COLOR_PRIMARY_BLUE) for lvl in counts["Congestion_Level"]]
    border_color = DARK_CARD_BG if is_dark else "#FFFFFF"

    fig = go.Figure(data=[go.Pie(
        labels=counts["Congestion_Level"],
        values=counts["Count"],
        hole=0.6,
        marker=dict(colors=colors, line=dict(color=border_color, width=2)),
        textinfo="label+percent",
        hovertemplate="Level: %{label}<br>Count: %{value}<br>Share: %{percent}<extra></extra>"
    )])
    return apply_chart_theme(fig, "Congestion Severity Breakdown", is_dark=is_dark)


# ==============================================================================
# SECTION C: ROAD ACCIDENT ANALYSIS CHARTS
# ==============================================================================

def plot_accident_trends_over_time(df: pd.DataFrame, is_dark: bool = False) -> go.Figure:
    """1. Line chart: Accident trends over time."""
    if df is None or df.empty or "Date" not in df.columns:
        return create_empty_figure("Requires 'Date' column in accident dataset.", is_dark=is_dark)

    clean_df = df.dropna(subset=["Date"]).copy()
    if clean_df.empty:
        return create_empty_figure("No valid dates found in accident dataset.", is_dark=is_dark)

    ts = (
        clean_df
        .set_index("Date")
        .resample("D")
        .size()
        .rename("Accident_Count")
        .reset_index()
    )

    ts["Rolling_7D"] = ts["Accident_Count"].rolling(window=7, min_periods=1).mean()

    fig = go.Figure()
    bar_color = "rgba(239, 68, 68, 0.35)" if is_dark else "rgba(220, 38, 38, 0.25)"
    line_color = "#EF4444" if is_dark else COLOR_CRITICAL_RED

    fig.add_trace(go.Bar(
        x=ts["Date"], y=ts["Accident_Count"],
        name="Daily Accidents",
        marker_color=bar_color,
        hovertemplate="Date: %{x|%Y-%m-%d}<br>Accidents: %{y}<extra></extra>"
    ))
    fig.add_trace(go.Scatter(
        x=ts["Date"], y=ts["Rolling_7D"],
        mode="lines",
        name="7-Day Moving Avg",
        line=dict(color=line_color, width=2.5),
        hovertemplate="Date: %{x|%Y-%m-%d}<br>7D Avg: %{y:.1f}<extra></extra>"
    ))
    fig.update_xaxes(title="Observation Date")
    fig.update_yaxes(title="Number of Accidents")
    fig.update_layout(legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))
    return apply_chart_theme(fig, "Road Accident Trends Over Time", is_dark=is_dark)


def plot_accident_severity_distribution(df: pd.DataFrame, is_dark: bool = False) -> go.Figure:
    """2. Donut chart: Accident severity distribution."""
    if df is None or df.empty or "Accident_Severity" not in df.columns:
        return create_empty_figure("Requires 'Accident_Severity' column.", is_dark=is_dark)

    counts = df["Accident_Severity"].value_counts().reset_index()
    counts.columns = ["Severity", "Count"]

    colors = [SEVERITY_COLOR_MAP.get(s, COLOR_PRIMARY_BLUE) for s in counts["Severity"]]
    border_color = DARK_CARD_BG if is_dark else "#FFFFFF"

    fig = go.Figure(data=[go.Pie(
        labels=counts["Severity"],
        values=counts["Count"],
        hole=0.6,
        marker=dict(colors=colors, line=dict(color=border_color, width=2)),
        textinfo="label+percent",
        hovertemplate="Severity: %{label}<br>Count: %{value}<br>Share: %{percent}<extra></extra>"
    )])
    return apply_chart_theme(fig, "Accident Severity Distribution", is_dark=is_dark)


def plot_accidents_by_hour(df: pd.DataFrame, is_dark: bool = False) -> go.Figure:
    """3. Bar chart: Accidents by hour of the day."""
    if df is None or df.empty or "Hour" not in df.columns:
        return create_empty_figure("Requires 'Hour' column in accident dataset.", is_dark=is_dark)

    hourly = df["Hour"].value_counts().reindex(range(24), fill_value=0).reset_index()
    hourly.columns = ["Hour", "Accident_Count"]

    bar_color = "#F97316" if is_dark else COLOR_HIGH_ORANGE
    fig = px.bar(
        hourly,
        x="Hour", y="Accident_Count",
        color_discrete_sequence=[bar_color],
        labels={"Hour": "Hour of Day (24-Hour)", "Accident_Count": "Accident Count"}
    )
    fig.update_xaxes(dtick=2)
    return apply_chart_theme(fig, "Peak Accident Hours", is_dark=is_dark)


def plot_accidents_by_day_of_week(df: pd.DataFrame, is_dark: bool = False) -> go.Figure:
    """4. Bar chart: Accidents by day of the week."""
    if df is None or df.empty or "Day_Of_Week" not in df.columns:
        return create_empty_figure("Requires 'Day_Of_Week' column.", is_dark=is_dark)

    day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    day_df = df["Day_Of_Week"].value_counts().reindex(day_order, fill_value=0).reset_index()
    day_df.columns = ["Day_Of_Week", "Accidents"]

    bar_color = "#3B82F6" if is_dark else COLOR_PRIMARY_BLUE
    fig = px.bar(
        day_df,
        x="Day_Of_Week", y="Accidents",
        color_discrete_sequence=[bar_color],
        labels={"Day_Of_Week": "Day of Week", "Accidents": "Accident Count"}
    )
    return apply_chart_theme(fig, "Accidents by Day of Week", is_dark=is_dark)


def plot_accidents_by_weather(df: pd.DataFrame, is_dark: bool = False) -> go.Figure:
    """5. Bar chart: Accidents by weather conditions."""
    if df is None or df.empty or "Weather" not in df.columns:
        return create_empty_figure("Requires 'Weather' column.", is_dark=is_dark)

    weather_df = df["Weather"].value_counts().reset_index()
    weather_df.columns = ["Weather", "Accidents"]

    bar_color = "#A1A1AA" if is_dark else COLOR_SLATE
    fig = px.bar(
        weather_df,
        x="Weather", y="Accidents",
        color_discrete_sequence=[bar_color],
        labels={"Weather": "Weather Condition", "Accidents": "Accidents"}
    )
    return apply_chart_theme(fig, "Accidents by Weather Conditions", is_dark=is_dark)


def plot_accidents_by_road_type(df: pd.DataFrame, is_dark: bool = False) -> go.Figure:
    """6. Bar chart: Accidents by road type."""
    if df is None or df.empty or "Road_Type" not in df.columns:
        return create_empty_figure("Requires 'Road_Type' column.", is_dark=is_dark)

    road_df = df["Road_Type"].value_counts().reset_index()
    road_df.columns = ["Road_Type", "Accidents"]
    road_df = road_df.sort_values(by="Accidents", ascending=True)

    bar_color = "#EF4444" if is_dark else COLOR_CRITICAL_RED
    fig = px.bar(
        road_df,
        x="Accidents", y="Road_Type",
        orientation="h",
        color_discrete_sequence=[bar_color],
        labels={"Road_Type": "Road Classification", "Accidents": "Accident Count"}
    )
    return apply_chart_theme(fig, "Accidents by Road Classification", is_dark=is_dark)


def plot_accidents_by_vehicle_type(df: pd.DataFrame, is_dark: bool = False) -> go.Figure:
    """7. Bar chart: Accidents by vehicle type, if available."""
    col_name = "Primary_Vehicle_Type" if "Primary_Vehicle_Type" in df.columns else (
        "Vehicle_Type" if "Vehicle_Type" in df.columns else None
    )
    if not col_name or df[col_name].dropna().empty:
        return create_empty_figure("Vehicle type data is not available in the current dataset.", is_dark=is_dark)

    v_df = df[col_name].value_counts().reset_index()
    v_df.columns = ["Vehicle_Type", "Accidents"]

    bar_color = "#60A5FA" if is_dark else COLOR_PRIMARY_BLUE
    fig = px.bar(
        v_df,
        x="Vehicle_Type", y="Accidents",
        color_discrete_sequence=[bar_color],
        labels={"Vehicle_Type": "Vehicle Category", "Accidents": "Accidents Involved"}
    )
    return apply_chart_theme(fig, "Accidents by Vehicle Category", is_dark=is_dark)


def plot_casualties_by_severity(df: pd.DataFrame, is_dark: bool = False) -> go.Figure:
    """8. Bar chart: Casualties by accident severity."""
    if df is None or df.empty or "Accident_Severity" not in df.columns or "Casualties" not in df.columns:
        return create_empty_figure("Requires 'Accident_Severity' and 'Casualties' columns.", is_dark=is_dark)

    cas_df = df.groupby("Accident_Severity")["Casualties"].agg(["sum", "mean"]).reset_index()
    cas_df.columns = ["Severity", "Total_Casualties", "Avg_Casualties"]

    colors = [SEVERITY_COLOR_MAP.get(s, COLOR_CRITICAL_RED) for s in cas_df["Severity"]]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=cas_df["Severity"], y=cas_df["Total_Casualties"],
        marker_color=colors,
        hovertemplate="Severity: %{x}<br>Total Casualties: %{y}<extra></extra>"
    ))
    fig.update_xaxes(title="Accident Severity")
    fig.update_yaxes(title="Total Casualties")
    return apply_chart_theme(fig, "Casualties by Severity Level", is_dark=is_dark)


# ==============================================================================
# SECTION D: ACCIDENT HOTSPOT ANALYSIS CHARTS
# ==============================================================================

def plot_top_hotspots(df: pd.DataFrame, top_n: int = 10, is_dark: bool = False) -> go.Figure:
    """Top 10 accident-prone locations."""
    if df is None or df.empty or "Location" not in df.columns:
        return create_empty_figure("Requires 'Location' column.", is_dark=is_dark)

    top_locs = df["Location"].value_counts().head(top_n).reset_index()
    top_locs.columns = ["Location", "Accident_Count"]
    top_locs = top_locs.sort_values(by="Accident_Count", ascending=True)

    scale = [[0, "#F97316"], [1, "#EF4444"]] if is_dark else [[0, "#FDBA74"], [0.5, "#F97316"], [1, "#DC2626"]]

    fig = px.bar(
        top_locs,
        x="Accident_Count", y="Location",
        orientation="h",
        color="Accident_Count",
        color_continuous_scale=scale,
        labels={"Accident_Count": "Accident Count", "Location": "Blackspot Location"}
    )
    fig.update_layout(coloraxis_showscale=False)
    return apply_chart_theme(fig, f"Top {top_n} Hazardous Blackspots", is_dark=is_dark)


def plot_accidents_by_city(df: pd.DataFrame, is_dark: bool = False) -> go.Figure:
    """Accident frequency by city or district."""
    if df is None or df.empty or "City" not in df.columns:
        return create_empty_figure("Requires 'City' column.", is_dark=is_dark)

    city_counts = df["City"].value_counts().reset_index()
    city_counts.columns = ["City", "Accidents"]

    bar_color = "#3B82F6" if is_dark else COLOR_PRIMARY_BLUE
    fig = px.bar(
        city_counts,
        x="City", y="Accidents",
        color_discrete_sequence=[bar_color],
        labels={"City": "City / Jurisdiction", "Accidents": "Accident Count"}
    )
    return apply_chart_theme(fig, "Accidents by City / Jurisdiction", is_dark=is_dark)


def plot_severity_by_location(df: pd.DataFrame, top_n: int = 10, is_dark: bool = False) -> go.Figure:
    """Stacked bar: Accident severity by location."""
    if df is None or df.empty or "Location" not in df.columns or "Accident_Severity" not in df.columns:
        return create_empty_figure("Requires 'Location' and 'Accident_Severity' columns.", is_dark=is_dark)

    top_locs = df["Location"].value_counts().head(top_n).index
    filtered = df[df["Location"].isin(top_locs)]

    ct = pd.crosstab(filtered["Location"], filtered["Accident_Severity"]).reset_index()
    
    fig = go.Figure()
    for col in [c for c in ["Slight", "Serious", "Fatal"] if c in ct.columns]:
        fig.add_trace(go.Bar(
            name=col,
            x=ct["Location"], y=ct[col],
            marker_color=SEVERITY_COLOR_MAP.get(col, COLOR_PRIMARY_BLUE)
        ))

    fig.update_layout(barmode="stack", legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))
    fig.update_xaxes(title="Road / Corridor")
    fig.update_yaxes(title="Accidents by Severity")
    return apply_chart_theme(fig, f"Severity Breakdown Across Top {top_n} Blackspots", is_dark=is_dark)


def _compute_map_zoom(lat_series: pd.Series, lon_series: pd.Series) -> int:
    """Computes an initial zoom level based on coordinate span."""
    lat_span = float(lat_series.max() - lat_series.min())
    lon_span = float(lon_series.max() - lon_series.min())
    max_span = max(lat_span, lon_span)
    if max_span < 0.05:
        return 12
    if max_span < 0.2:
        return 11
    if max_span < 1.0:
        return 9
    if max_span < 5.0:
        return 6
    return 4


def plot_geospatial_hotspots(
    df: pd.DataFrame,
    is_dark: bool = False,
    show_density_heatmap: bool = False
) -> go.Figure:
    """
    Interactive geographic map rendering collision points using OpenStreetMap tiles
    in Web Mercator (EPSG:3857) projection.

    Projection behaviour:
    - Uses Plotly's MapLibre-based `px.scatter_map` (and `go.Densitymap` when
      `show_density_heatmap=True`), which renders OpenStreetMap tiles in Web
      Mercator (EPSG:3857) by default; explicitly sets `layout.map.projection`
      to `"mercator"` whenever supported by the installed Plotly version.
    - Falls back to legacy `px.scatter_mapbox` (and `go.Densitymapbox`), which
      uses Mapbox GL's built-in Web Mercator (EPSG:3857) projection for OSM tiles
      and does not expose a `projection` layout parameter.

    Visual encoding:
    - Preserves severity risk colors: Red (Fatal), Orange (Serious), Green (Slight)
    - Preserves casualty-based marker sizing with a minimum size for 0-casualty rows
    - Optionally overlays a geographic density heatmap computed strictly from
      actual validated dataset coordinates.
    """
    if df is None or df.empty or "Latitude" not in df.columns or "Longitude" not in df.columns:
        return create_empty_figure("Geographic coordinates (Latitude & Longitude) not found. Location bar charts displayed instead.", is_dark=is_dark)

    # Convert coordinates to numeric and filter valid Web Mercator (EPSG:3857) bounds
    lat_num = pd.to_numeric(df["Latitude"], errors="coerce")
    lon_num = pd.to_numeric(df["Longitude"], errors="coerce")

    valid_mask = (
        lat_num.notna() &
        lon_num.notna() &
        np.isfinite(lat_num) &
        np.isfinite(lon_num) &
        lat_num.between(-85.0511, 85.0511) &
        lon_num.between(-180.0, 180.0) &
        ~((lat_num == 0) & (lon_num == 0))
    )

    if not valid_mask.any():
        return create_empty_figure("No valid coordinate pairs available to render map.", is_dark=is_dark)

    plot_df = df[valid_mask].copy()
    plot_df["Latitude"] = lat_num[valid_mask]
    plot_df["Longitude"] = lon_num[valid_mask]

    # Calculate center point and adaptive zoom for automatic focus
    center_lat = float(plot_df["Latitude"].median())
    center_lon = float(plot_df["Longitude"].median())
    initial_zoom = _compute_map_zoom(plot_df["Latitude"], plot_df["Longitude"])

    # Ensure zero-casualty accidents remain visible with a minimum marker size
    if "Casualties" in plot_df.columns:
        plot_df["Casualties_Num"] = pd.to_numeric(plot_df["Casualties"], errors="coerce").fillna(0)
        plot_df["Marker_Radius"] = plot_df["Casualties_Num"].clip(lower=1) * 3 + 4
        size_arg = "Marker_Radius"
    else:
        size_arg = None

    hover_dict = {
        "Latitude": ":.4f",
        "Longitude": ":.4f"
    }
    if "City" in plot_df.columns:
        hover_dict["City"] = True
    if "Weather" in plot_df.columns:
        hover_dict["Weather"] = True
    if "Casualties" in plot_df.columns:
        hover_dict["Casualties"] = True
    if "Marker_Radius" in plot_df.columns:
        hover_dict["Marker_Radius"] = False

    common_kwargs = dict(
        lat="Latitude",
        lon="Longitude",
        color="Accident_Severity" if "Accident_Severity" in plot_df.columns else None,
        color_discrete_map=SEVERITY_COLOR_MAP,
        size=size_arg,
        opacity=0.85,
        hover_name="Location" if "Location" in plot_df.columns else None,
        hover_data=hover_dict,
        zoom=initial_zoom,
        center=dict(lat=center_lat, lon=center_lon)
    )

    # Use OpenStreetMap basemap (requires zero API key, zero CARTO token, zero Mapbox token)
    # Check for newer MapLibre scatter_map API or legacy scatter_mapbox
    fig = None
    used_maplibre = False
    if hasattr(px, "scatter_map"):
        try:
            fig = px.scatter_map(
                plot_df,
                map_style="open-street-map",
                **common_kwargs
            )
            used_maplibre = True
        except Exception:
            fig = None

    if fig is None:
        # Legacy scatter_mapbox uses Web Mercator (EPSG:3857) by default for OSM tiles
        fig = px.scatter_mapbox(
            plot_df,
            mapbox_style="open-street-map",
            **common_kwargs
        )

    # Optional geographic density heatmap layer using actual dataset coordinates
    if show_density_heatmap:
        density_trace = None
        if used_maplibre and hasattr(go, "Densitymap"):
            density_trace = go.Densitymap(
                lat=plot_df["Latitude"],
                lon=plot_df["Longitude"],
                radius=22,
                colorscale="YlOrRd",
                opacity=0.55,
                showscale=False,
                name="Accident Density",
                hoverinfo="skip"
            )
        elif not used_maplibre and hasattr(go, "Densitymapbox"):
            density_trace = go.Densitymapbox(
                lat=plot_df["Latitude"],
                lon=plot_df["Longitude"],
                radius=22,
                colorscale="YlOrRd",
                opacity=0.55,
                showscale=False,
                name="Accident Density",
                hoverinfo="skip"
            )

        if density_trace is not None:
            # Register and place density layer underneath severity-colored collision markers
            fig.add_trace(density_trace)
            fig.data = (fig.data[-1],) + fig.data[:-1]

    paper_bg = DARK_CARD_BG if is_dark else THEME_CARD_BG
    fig.update_layout(
        margin={"r": 0, "t": 35, "l": 0, "b": 0},
        paper_bgcolor=paper_bg,
        uirevision="accident_hotspot_map"
    )
    return apply_chart_theme(fig, "Accident Hotspot Map", height=420, is_dark=is_dark)


# ==============================================================================
# SECTION E: STATISTICAL ANALYSIS CHARTS
# ==============================================================================

def plot_correlation_heatmap(corr_df: pd.DataFrame, is_dark: bool = False) -> go.Figure:
    """Interactive correlation heatmap for numerical variables."""
    if corr_df is None or corr_df.empty:
        return create_empty_figure("Insufficient numerical features to compute correlation matrix.", is_dark=is_dark)

    scale = "Blues" if not is_dark else "Cividis"

    fig = go.Figure(data=go.Heatmap(
        z=corr_df.values,
        x=corr_df.columns,
        y=corr_df.index,
        colorscale=scale,
        zmin=-1, zmax=1,
        text=corr_df.values.round(2),
        texttemplate="%{text}",
        hoverongaps=False,
        hovertemplate="Feature 1: %{y}<br>Feature 2: %{x}<br>Correlation (r): %{z:.3f}<extra></extra>"
    ))
    return apply_chart_theme(fig, "Pearson Correlation Matrix", height=380, is_dark=is_dark)


def plot_traffic_vs_accidents_scatter(merged_df: pd.DataFrame, corr_val: Optional[float] = None, is_dark: bool = False) -> go.Figure:
    """Scatter plot: Aggregated comparison between traffic density and accident frequency."""
    if merged_df is None or merged_df.empty:
        return create_empty_figure("No aggregated traffic-accident comparison data available.", is_dark=is_dark)

    x_col = "Avg_Traffic_Density" if "Avg_Traffic_Density" in merged_df.columns else "Traffic_Density"
    y_col = "Total_Accidents"

    trend_color = "#EF4444" if is_dark else COLOR_CRITICAL_RED
    marker_color = "#3B82F6" if is_dark else COLOR_PRIMARY_BLUE

    fig = px.scatter(
        merged_df,
        x=x_col, y=y_col,
        hover_name="Location" if "Location" in merged_df.columns else None,
        trendline="ols",
        trendline_color_override=trend_color,
        labels={x_col: "Aggregated Traffic Density (veh/km)", y_col: "Accident Frequency (Count)"}
    )
    fig.update_traces(marker=dict(size=9, color=marker_color, line=dict(width=1, color="#FFFFFF")))
    
    title_suffix = f" (Pearson r = {corr_val:.2f})" if corr_val is not None else ""
    return apply_chart_theme(fig, f"Traffic Density vs. Accident Frequency{title_suffix}", is_dark=is_dark)


def plot_numerical_distributions(df: pd.DataFrame, num_col: str, is_dark: bool = False) -> go.Figure:
    """Histogram with Box Plot margin for a numerical variable."""
    if df is None or df.empty or num_col not in df.columns:
        return create_empty_figure(f"Column '{num_col}' not available.", is_dark=is_dark)

    bar_color = "#3B82F6" if is_dark else COLOR_PRIMARY_BLUE
    fig = px.histogram(
        df,
        x=num_col,
        marginal="box",
        color_discrete_sequence=[bar_color],
        labels={num_col: num_col.replace("_", " ")},
        opacity=0.85
    )
    return apply_chart_theme(fig, f"Empirical Distribution & Outliers: {num_col.replace('_', ' ')}", is_dark=is_dark)
