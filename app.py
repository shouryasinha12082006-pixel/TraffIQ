import sys
import os
import warnings
from typing import Optional
import streamlit as st

# Suppress Streamlit future deprecation notices for a clean terminal output
warnings.filterwarnings("ignore", message=".*use_container_width.*")

# Automatically launch via `streamlit run` if executed as standard python script (e.g. VS Code Run button)
if not st.runtime.exists():
    try:
        from streamlit.web import cli as stcli
        sys.argv = ["streamlit", "run", sys.argv[0]]
        sys.exit(stcli.main())
    except Exception as e:
        print(f"To launch this Streamlit app, please run:\n  streamlit run \"{sys.argv[0]}\"")
        sys.exit(1)

import pandas as pd
import numpy as np

# Internal module imports
from data_loader import load_traffic_dataset, load_accident_dataset
from data_cleaning import clean_traffic_data, clean_accident_data
from analysis import (
    calculate_kpis,
    compute_descriptive_stats,
    compute_correlation_matrix,
    generate_automated_summary,
    cross_analyze_traffic_and_accidents,
    compute_key_analytical_insights
)
import visualizations as viz

# -----------------------------------------------------------------------------
# 1. PAGE CONFIGURATION
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="TraffIQ | Smart City Analytics",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize Session State
def initialize_app_state():
    """Initializes default paths and state indicators."""
    base_dir = os.path.dirname(os.path.abspath(__file__))
    sample_traffic_path = os.path.join(base_dir, "data", "sample_traffic_data.csv")
    sample_accident_path = os.path.join(base_dir, "data", "sample_accident_data.csv")

    if "dark_mode" not in st.session_state:
        st.session_state.dark_mode = False

    if "raw_traffic_df" not in st.session_state:
        st.session_state.raw_traffic_df = None
        st.session_state.clean_traffic_df = None
        st.session_state.traffic_map = {}
        st.session_state.traffic_warnings = []
        st.session_state.traffic_source_name = "Built-in Synthetic Data"

    if "raw_accident_df" not in st.session_state:
        st.session_state.raw_accident_df = None
        st.session_state.clean_accident_df = None
        st.session_state.accident_map = {}
        st.session_state.accident_warnings = []
        st.session_state.accident_source_name = "Built-in Synthetic Data"

    # Load defaults if not already present
    if st.session_state.raw_traffic_df is None and os.path.exists(sample_traffic_path):
        df, mapping, warns = load_traffic_dataset(sample_traffic_path)
        if df is not None:
            clean_df, _ = clean_traffic_data(df, mapping)
            st.session_state.raw_traffic_df = df
            st.session_state.clean_traffic_df = clean_df
            st.session_state.traffic_map = mapping
            st.session_state.traffic_warnings = warns

    if st.session_state.raw_accident_df is None and os.path.exists(sample_accident_path):
        df, mapping, warns = load_accident_dataset(sample_accident_path)
        if df is not None:
            clean_df, _ = clean_accident_data(df, mapping)
            st.session_state.raw_accident_df = df
            st.session_state.clean_accident_df = clean_df
            st.session_state.accident_map = mapping
            st.session_state.accident_warnings = warns

initialize_app_state()


# -----------------------------------------------------------------------------
# 2. SIDEBAR NAVIGATION, THEME TOGGLE, DATASET MANAGEMENT & FILTERS
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        """
        <div class="sidebar-brand">
            <div style="font-size: 42px; margin-bottom: 12px; line-height: 1;">
                🚦
            </div>
            <div class="sidebar-title">TraffIQ</div>
            <div class="sidebar-subtitle">Smart City Analytics Platform</div>
        </div>
        """,
        unsafe_allow_html=True
    )

    # Theme Toggle Switch
    st.markdown('<div class="sidebar-section-label">Appearance</div>', unsafe_allow_html=True)
    dark_mode = st.toggle("🌙 Dark Mode", value=st.session_state.dark_mode, key="theme_toggle")
    st.session_state.dark_mode = dark_mode

    st.markdown('<div class="sidebar-section-label">Navigation</div>', unsafe_allow_html=True)
    section_choice = st.radio(
        "Navigation",
        [
            "Overview Dashboard",
            "Traffic Congestion Analysis",
            "Road Accident Analysis",
            "Accident Hotspot Analysis",
            "Statistical Analysis",
            "Dataset Explorer"
        ],
        index=0,
        label_visibility="collapsed"
    )
    
    st.markdown('<div class="sidebar-section-label">Dataset Management</div>', unsafe_allow_html=True)
    data_mode = st.radio(
        "Ingestion Mode",
        ["Default Demo Datasets", "Upload Custom CSVs"],
        index=0,
        label_visibility="collapsed"
    )
    
    if data_mode == "Upload Custom CSVs":
        uploaded_traffic = st.file_uploader("Traffic Dataset (CSV)", type=["csv"], key="traffic_up")
        if uploaded_traffic is not None:
            raw_t, map_t, w_t = load_traffic_dataset(uploaded_traffic)
            if raw_t is not None:
                cleaned_t, _ = clean_traffic_data(raw_t, map_t)
                st.session_state.raw_traffic_df = raw_t
                st.session_state.clean_traffic_df = cleaned_t
                st.session_state.traffic_map = map_t
                st.session_state.traffic_warnings = w_t
                st.session_state.traffic_source_name = uploaded_traffic.name
                st.success(f"Loaded: {uploaded_traffic.name}")
            else:
                st.error("Error loading traffic file.")

        uploaded_acc = st.file_uploader("Accident Dataset (CSV)", type=["csv"], key="acc_up")
        if uploaded_acc is not None:
            raw_a, map_a, w_a = load_accident_dataset(uploaded_acc)
            if raw_a is not None:
                cleaned_a, _ = clean_accident_data(raw_a, map_a)
                st.session_state.raw_accident_df = raw_a
                st.session_state.clean_accident_df = cleaned_a
                st.session_state.accident_map = map_a
                st.session_state.accident_warnings = w_a
                st.session_state.accident_source_name = uploaded_acc.name
                st.success(f"Loaded: {uploaded_acc.name}")
            else:
                st.error("Error loading accident file.")
    else:
        base_dir = os.path.dirname(os.path.abspath(__file__))
        sample_traffic_path = os.path.join(base_dir, "data", "sample_traffic_data.csv")
        sample_accident_path = os.path.join(base_dir, "data", "sample_accident_data.csv")
        if st.button("Reload Built-in Sample Datasets", use_container_width=True):
            raw_t, map_t, w_t = load_traffic_dataset(sample_traffic_path)
            if raw_t is not None:
                cleaned_t, _ = clean_traffic_data(raw_t, map_t)
                st.session_state.raw_traffic_df = raw_t
                st.session_state.clean_traffic_df = cleaned_t
                st.session_state.traffic_map = map_t
                st.session_state.traffic_source_name = "Built-in Synthetic Data"
            raw_a, map_a, w_a = load_accident_dataset(sample_accident_path)
            if raw_a is not None:
                cleaned_a, _ = clean_accident_data(raw_a, map_a)
                st.session_state.raw_accident_df = raw_a
                st.session_state.clean_accident_df = cleaned_a
                st.session_state.accident_map = map_a
                st.session_state.accident_source_name = "Built-in Synthetic Data"
            st.info("Default demonstration datasets reloaded.")

    # Status Cards
    st.markdown('<div class="sidebar-section-label">Dataset Status</div>', unsafe_allow_html=True)
    t_status = "Active" if st.session_state.clean_traffic_df is not None else "Not Loaded"
    a_status = "Active" if st.session_state.clean_accident_df is not None else "Not Loaded"
    
    col_s1, col_s2 = st.columns(2)
    with col_s1:
        st.caption(f"**Traffic:** {t_status}")
    with col_s2:
        st.caption(f"**Accidents:** {a_status}")

    st.markdown('<div class="sidebar-section-label">Interactive Filters</div>', unsafe_allow_html=True)
    
    # Extract unique values for filtering
    cities_available = set()
    roads_available = set()
    weather_available = set()
    severities_available = set()
    vehicles_available = set()
    min_date = None
    max_date = None

    for df in [st.session_state.clean_traffic_df, st.session_state.clean_accident_df]:
        if df is not None and not df.empty:
            if "City" in df.columns:
                cities_available.update(df["City"].dropna().unique())
            if "Road_Type" in df.columns:
                roads_available.update(df["Road_Type"].dropna().unique())
            if "Weather" in df.columns:
                weather_available.update(df["Weather"].dropna().unique())
            if "Date" in df.columns and pd.api.types.is_datetime64_any_dtype(df["Date"]):
                valid_d = df["Date"].dropna()
                if not valid_d.empty:
                    d_min, d_max = valid_d.min().date(), valid_d.max().date()
                    min_date = min(min_date, d_min) if min_date else d_min
                    max_date = max(max_date, d_max) if max_date else d_max

    if st.session_state.clean_accident_df is not None and not st.session_state.clean_accident_df.empty:
        if "Accident_Severity" in st.session_state.clean_accident_df.columns:
            severities_available.update(st.session_state.clean_accident_df["Accident_Severity"].dropna().unique())
        if "Primary_Vehicle_Type" in st.session_state.clean_accident_df.columns:
            vehicles_available.update(st.session_state.clean_accident_df["Primary_Vehicle_Type"].dropna().unique())

    # Date Range Filter
    date_filter = None
    if min_date and max_date and min_date <= max_date:
        date_filter = st.date_input("Date Range", value=(min_date, max_date), min_value=min_date, max_value=max_date)

    city_filter = st.multiselect("City / District", options=sorted(list(cities_available)), default=[])
    road_filter = st.multiselect("Road Type", options=sorted(list(roads_available)), default=[])
    weather_filter = st.multiselect("Weather Condition", options=sorted(list(weather_available)), default=[])
    severity_filter = st.multiselect("Accident Severity", options=sorted(list(severities_available)), default=[])
    vehicle_filter = st.multiselect("Vehicle Type", options=sorted(list(vehicles_available)), default=[])
    
    time_slots = ["Morning Peak (6-11)", "Mid-Day (11-16)", "Evening Peak (16-21)", "Night / Early Morning (21-6)"]
    slot_filter = st.multiselect("Time Period of Day", options=time_slots, default=[])


# -----------------------------------------------------------------------------
# 3. DYNAMIC BOUNCY & INTERACTIVE CSS (LIGHT VS. DARK GREY/WHITE/BLACK)
# -----------------------------------------------------------------------------
if dark_mode:
    # DARK MODE: Dark Grey, White, Black - strictly NO navy or dark blue!
    theme_css = """
    <style>
        .stApp {
            background-color: #121214;
            color: #FFFFFF;
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;
        }

        /* Seamless Top Header & Toolbar Area - Completely eliminates the white/light strip */
        header[data-testid="stHeader"],
        .stAppHeader,
        div[data-testid="stHeader"],
        header[data-testid="stHeader"] > div {
            background-color: #121214 !important;
            background: #121214 !important;
            color: #FFFFFF !important;
            border-bottom: 1px solid #27272A !important;
        }
        [data-testid="stToolbar"] {
            background-color: transparent !important;
            color: #E5E7EB !important;
        }
        header[data-testid="stHeader"] button,
        header[data-testid="stHeader"] svg,
        [data-testid="stToolbar"] button,
        [data-testid="stToolbar"] svg,
        [data-testid="stActionButtonIcon"] {
            color: #E5E7EB !important;
            fill: #E5E7EB !important;
        }
        header[data-testid="stHeader"] button:hover,
        [data-testid="stToolbar"] button:hover {
            background-color: #2D2D35 !important;
            color: #FFFFFF !important;
        }
        /* Hide unwanted top decoration strip */
        [data-testid="stDecoration"],
        div[data-testid="stDecoration"] {
            display: none !important;
            background: transparent !important;
        }

        /* Dark Mode Button Styling (Medium-Dark Grey #2D2D35, Text #E5E7EB, Border #454550) */
        button,
        div.stButton > button,
        div.stDownloadButton > button,
        [data-testid="baseButton-secondary"],
        [data-testid="baseButton-primary"],
        [data-testid="stFileUploader"] button,
        [data-testid="stFileUploaderDropzone"] button,
        .stFileUploader section button {
            background-color: #2D2D35 !important;
            color: #E5E7EB !important;
            border: 1px solid #454550 !important;
            border-radius: 6px !important;
            font-weight: 600 !important;
            transition: all 0.25s cubic-bezier(0.34, 1.56, 0.64, 1) !important;
            box-shadow: 0 1px 3px rgba(0, 0, 0, 0.25) !important;
        }

        /* Button Hover State: Slightly lighter grey #3A3A44 with clear visible text */
        button:hover,
        div.stButton > button:hover,
        div.stDownloadButton > button:hover,
        [data-testid="baseButton-secondary"]:hover,
        [data-testid="baseButton-primary"]:hover,
        [data-testid="stFileUploader"] button:hover,
        [data-testid="stFileUploaderDropzone"] button:hover,
        .stFileUploader section button:hover {
            background-color: #3A3A44 !important;
            color: #FFFFFF !important;
            border-color: #5D5D6A !important;
            transform: translateY(-2px) scale(1.01) !important;
            box-shadow: 0 4px 12px rgba(0, 0, 0, 0.4) !important;
        }

        /* Button Active / Press State */
        button:active,
        div.stButton > button:active,
        div.stDownloadButton > button:active,
        [data-testid="baseButton-secondary"]:active,
        [data-testid="baseButton-primary"]:active {
            background-color: #26262D !important;
            transform: translateY(0) scale(0.99) !important;
        }

        /* Button Focus State */
        button:focus:not(:active),
        div.stButton > button:focus:not(:active),
        div.stDownloadButton > button:focus:not(:active) {
            border-color: #6B7280 !important;
            box-shadow: 0 0 0 2px rgba(229, 231, 235, 0.15) !important;
        }

        /* File Uploader Dropzone in Dark Mode */
        [data-testid="stFileUploaderDropzone"],
        [data-testid="stFileUploaderDropzone"] > div {
            background-color: #232328 !important;
            border-color: #383840 !important;
            color: #E4E4E7 !important;
        }
        [data-testid="stFileUploaderDropzone"]:hover {
            border-color: #52525B !important;
            background-color: #28282F !important;
        }
        [data-testid="stFileUploader"] small,
        [data-testid="stFileUploader"] span {
            color: #A1A1AA !important;
        }

        [data-testid="stSidebar"] {
            background-color: #18181B;
            border-right: 1px solid #27272A;
            color: #FFFFFF;
        }
        [data-testid="stSidebar"] * {
            color: #E4E4E7;
        }
        .sidebar-brand {
            padding: 8px 0 14px 0;
            border-bottom: 1px solid #27272A;
            margin-bottom: 14px;
        }
        .sidebar-title {
            font-size: 16px;
            font-weight: 800;
            color: #FFFFFF;
            letter-spacing: 0.6px;
            margin: 0;
        }
        .sidebar-subtitle {
            font-size: 11px;
            font-weight: 500;
            color: #A1A1AA;
            margin-top: 2px;
        }
        .sidebar-section-label {
            font-size: 10px;
            font-weight: 700;
            color: #71717A;
            text-transform: uppercase;
            letter-spacing: 0.6px;
            margin-top: 14px;
            margin-bottom: 6px;
        }

        /* Widget Labels */
        [data-testid="stWidgetLabel"] p,
        [data-testid="stWidgetLabel"] label,
        [data-testid="stWidgetLabel"] span {
            color: #E5E7EB !important;
            font-weight: 600 !important;
            font-size: 13px !important;
        }

        /* BaseWeb Select & MultiSelect Input Controls */
        [data-testid="stSidebar"] div[data-baseweb="select"] > div,
        div[data-baseweb="select"] > div {
            background-color: #25252D !important;
            border: 1px solid #454550 !important;
            border-radius: 6px !important;
            color: #E5E7EB !important;
            min-height: 40px !important;
            transition: border-color 0.2s ease, box-shadow 0.2s ease !important;
        }
        [data-testid="stSidebar"] div[data-baseweb="select"] > div:hover,
        div[data-baseweb="select"] > div:hover {
            border-color: #6B7280 !important;
        }
        [data-testid="stSidebar"] div[data-baseweb="select"] > div:focus-within,
        div[data-baseweb="select"] > div:focus-within {
            border-color: #3B82F6 !important;
            box-shadow: 0 0 0 1px #3B82F6 !important;
        }
        div[data-baseweb="select"] > div > div {
            background-color: transparent !important;
        }
        div[data-baseweb="select"] input {
            background-color: transparent !important;
            color: #E5E7EB !important;
            -webkit-text-fill-color: #E5E7EB !important;
        }

        /* BaseWeb Date Input Controls */
        [data-testid="stDateInput"] div[data-baseweb="input"],
        div[data-baseweb="input"] {
            background-color: #25252D !important;
            border: 1px solid #454550 !important;
            border-radius: 6px !important;
            min-height: 40px !important;
            transition: border-color 0.2s ease, box-shadow 0.2s ease !important;
        }
        [data-testid="stDateInput"] div[data-baseweb="input"]:hover,
        div[data-baseweb="input"]:hover {
            border-color: #6B7280 !important;
        }
        [data-testid="stDateInput"] div[data-baseweb="input"]:focus-within,
        div[data-baseweb="input"]:focus-within {
            border-color: #3B82F6 !important;
            box-shadow: 0 0 0 1px #3B82F6 !important;
        }
        [data-testid="stDateInput"] div[data-baseweb="base-input"],
        [data-testid="stDateInput"] div[data-baseweb="input"] > div,
        div[data-baseweb="base-input"] {
            background-color: transparent !important;
        }
        [data-testid="stDateInput"] input,
        div[data-baseweb="base-input"] input {
            background-color: transparent !important;
            color: #E5E7EB !important;
            -webkit-text-fill-color: #E5E7EB !important;
            font-weight: 500 !important;
        }

        /* Placeholder Text Styling */
        input::placeholder,
        textarea::placeholder,
        [data-testid="stDateInput"] input::placeholder,
        div[data-baseweb="select"] input::placeholder,
        div[data-baseweb="base-input"] input::placeholder {
            color: #9CA3AF !important;
            -webkit-text-fill-color: #9CA3AF !important;
            opacity: 1 !important;
        }
        div[data-baseweb="select"] [class*="placeholder"],
        div[data-baseweb="select"] [class*="Placeholder"],
        div[data-baseweb="select"] span[class*="placeholder"],
        div[data-baseweb="select"] div[aria-hidden="true"],
        div[data-baseweb="select"] [data-placeholder="true"] {
            color: #9CA3AF !important;
            -webkit-text-fill-color: #9CA3AF !important;
        }

        /* Dropdown Arrow & Action Icons */
        div[data-baseweb="select"] svg,
        div[data-baseweb="select"] svg path,
        div[data-baseweb="input"] svg,
        div[data-baseweb="input"] svg path,
        [data-testid="stDateInput"] svg,
        [data-testid="stDateInput"] svg path,
        [data-testid="stSelectbox"] svg,
        [data-testid="stSelectbox"] svg path,
        [data-testid="stMultiSelect"] svg,
        [data-testid="stMultiSelect"] svg path {
            fill: #9CA3AF !important;
            color: #9CA3AF !important;
        }

        /* MultiSelect Selected Tags */
        div[data-baseweb="tag"],
        span[data-baseweb="tag"] {
            background-color: #334155 !important;
            border: 1px solid #475569 !important;
            border-radius: 4px !important;
        }
        div[data-baseweb="tag"] span,
        span[data-baseweb="tag"] span {
            color: #E5E7EB !important;
        }
        div[data-baseweb="tag"] svg,
        span[data-baseweb="tag"] svg {
            fill: #9CA3AF !important;
            color: #9CA3AF !important;
        }
        div[data-baseweb="tag"] svg:hover,
        span[data-baseweb="tag"] svg:hover {
            fill: #EF4444 !important;
            color: #EF4444 !important;
        }

        /* Dropdown Popover and Menu (rendered inside or portal root) */
        div[data-baseweb="popover"],
        div[data-baseweb="popover"] > div,
        div[data-baseweb="popover"] ul {
            background-color: #25252D !important;
        }
        ul[data-baseweb="menu"],
        [data-baseweb="menu"] {
            background-color: #25252D !important;
            border: 1px solid #454550 !important;
            border-radius: 6px !important;
            box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.6) !important;
            padding: 4px 0 !important;
        }
        li[data-baseweb="menu-item"],
        li[role="option"],
        [data-baseweb="menu-item"] {
            background-color: #25252D !important;
            color: #E5E7EB !important;
            font-size: 13px !important;
            padding: 8px 14px !important;
            transition: background-color 0.15s ease !important;
        }
        li[data-baseweb="menu-item"] *,
        li[role="option"] * {
            color: #E5E7EB !important;
        }
        li[data-baseweb="menu-item"]:hover,
        li[role="option"]:hover,
        li[data-baseweb="menu-item"]:focus,
        li[role="option"]:focus,
        li[data-baseweb="menu-item"][aria-selected="false"]:hover,
        li[role="option"][aria-selected="false"]:hover {
            background-color: #334155 !important;
            color: #FFFFFF !important;
        }
        li[data-baseweb="menu-item"]:hover *,
        li[role="option"]:hover * {
            color: #FFFFFF !important;
        }
        li[data-baseweb="menu-item"][aria-selected="true"],
        li[role="option"][aria-selected="true"],
        li[aria-selected="true"] {
            background-color: #334155 !important;
            color: #FFFFFF !important;
            font-weight: 600 !important;
        }
        li[data-baseweb="menu-item"][aria-selected="true"] *,
        li[role="option"][aria-selected="true"] * {
            color: #FFFFFF !important;
        }
        li[data-baseweb="menu-item"] input[type="checkbox"] {
            accent-color: #3B82F6 !important;
        }

        /* Calendar Popover (st.date_input) */
        div[data-baseweb="calendar"] {
            background-color: #25252D !important;
            color: #E5E7EB !important;
            border-radius: 8px !important;
            border: 1px solid #454550 !important;
        }
        div[data-baseweb="calendar"] * {
            color: #E5E7EB !important;
        }
        div[data-baseweb="calendar"] header {
            background-color: #25252D !important;
            border-bottom: 1px solid #454550 !important;
        }
        div[data-baseweb="calendar"] header * {
            color: #E5E7EB !important;
        }
        div[data-baseweb="calendar"] header button {
            background-color: #2D2D35 !important;
            border: 1px solid #454550 !important;
            border-radius: 4px !important;
            color: #E5E7EB !important;
        }
        div[data-baseweb="calendar"] header button:hover {
            background-color: #3A3A44 !important;
            color: #FFFFFF !important;
        }
        div[data-baseweb="calendar"] [role="grid"] {
            background-color: #25252D !important;
        }
        div[data-baseweb="calendar"] [role="columnheader"] {
            color: #9CA3AF !important;
        }
        div[data-baseweb="calendar"] [role="gridcell"] {
            background-color: transparent !important;
        }
        div[data-baseweb="calendar"] [role="gridcell"] > div {
            background-color: transparent !important;
            color: #E5E7EB !important;
            border-radius: 4px !important;
        }
        div[data-baseweb="calendar"] [role="gridcell"] > div:hover {
            background-color: #334155 !important;
            color: #FFFFFF !important;
        }
        div[data-baseweb="calendar"] [aria-selected="true"] {
            background-color: #334155 !important;
            color: #FFFFFF !important;
        }
        div[data-baseweb="calendar"] [aria-selected="true"] > div {
            background-color: #3B82F6 !important;
            color: #FFFFFF !important;
        }

        /* Top Header */
        .smart-header {
            background-color: #1E1E22;
            border: 1px solid #333338;
            border-radius: 8px;
            padding: 16px 24px;
            margin-bottom: 20px;
            display: flex;
            flex-direction: column;
            justify-content: center;
            box-shadow: 0 4px 12px rgba(0,0,0,0.25);
            animation: bounceEntrance 0.5s cubic-bezier(0.34, 1.56, 0.64, 1);
        }
        .header-main-title {
            color: #FFFFFF;
            font-size: 20px;
            font-weight: 800;
            letter-spacing: 0.8px;
            margin: 0;
            display: flex;
            align-items: center;
            gap: 8px;
        }
        .header-main-title .dot-indicator {
            height: 9px;
            width: 9px;
            background-color: #FFFFFF;
            box-shadow: 0 0 8px #FFFFFF;
            border-radius: 50%;
            display: inline-block;
            animation: pulseBounce 2s infinite ease-in-out;
        }
        .header-subtitle {
            color: #E4E4E7;
            font-size: 13px;
            font-weight: 600;
            margin-top: 3px;
        }
        .header-academic-tag {
            color: #A1A1AA;
            font-size: 12px;
            font-weight: 400;
            margin-top: 2px;
        }

        /* Bouncy KPI Cards */
        .kpi-row {
            display: grid;
            grid-template-columns: repeat(5, 1fr);
            gap: 14px;
            margin-bottom: 22px;
        }
        @media (max-width: 1024px) {
            .kpi-row { grid-template-columns: repeat(2, 1fr); }
        }
        @media (max-width: 640px) {
            .kpi-row { grid-template-columns: 1fr; }
        }
        .kpi-card {
            background-color: #1E1E22;
            border: 1px solid #333338;
            border-radius: 8px;
            padding: 14px 18px;
            box-shadow: 0 2px 6px rgba(0,0,0,0.2);
            transition: transform 0.32s cubic-bezier(0.34, 1.56, 0.64, 1), box-shadow 0.32s cubic-bezier(0.34, 1.56, 0.64, 1), border-color 0.2s ease;
            position: relative;
            cursor: pointer;
            user-select: none;
        }
        .kpi-card:hover {
            transform: translateY(-7px) scale(1.025);
            box-shadow: 0 14px 28px -4px rgba(0,0,0,0.5);
            border-color: #71717A;
        }
        .kpi-card:active {
            transform: translateY(-2px) scale(0.99);
        }
        .kpi-card::before {
            content: '';
            position: absolute;
            top: 0; left: 0; right: 0;
            height: 3px;
            border-top-left-radius: 8px;
            border-top-right-radius: 8px;
            background-color: #3F3F46;
        }
        .kpi-card.blue::before { background-color: #3B82F6; }
        .kpi-card.red::before { background-color: #EF4444; }
        .kpi-card.orange::before { background-color: #F97316; }
        .kpi-card.green::before { background-color: #22C55E; }
        .kpi-card.navy::before { background-color: #FFFFFF; }

        .kpi-label {
            font-size: 11px;
            color: #A1A1AA;
            text-transform: uppercase;
            font-weight: 600;
            letter-spacing: 0.5px;
        }
        .kpi-value {
            font-size: 22px;
            font-weight: 700;
            color: #FFFFFF;
            margin-top: 4px;
            line-height: 1.2;
        }
        .kpi-subtext {
            font-size: 11px;
            color: #71717A;
            margin-top: 4px;
        }

        /* Section Subheadings */
        .section-title {
            color: #FFFFFF;
            font-size: 15px;
            font-weight: 700;
            letter-spacing: 0.3px;
            margin-top: 8px;
            margin-bottom: 12px;
            display: flex;
            align-items: center;
            gap: 6px;
        }

        /* Bouncy Insights Grid */
        .insights-grid {
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 14px;
            margin-bottom: 24px;
            width: 100%;
            box-sizing: border-box;
        }
        @media (max-width: 1024px) {
            .insights-grid { grid-template-columns: repeat(2, 1fr); }
        }
        @media (max-width: 640px) {
            .insights-grid { grid-template-columns: 1fr; }
        }
        .insight-card {
            background-color: #1E1E22;
            border: 1px solid #333338;
            border-radius: 8px;
            padding: 14px 16px;
            box-shadow: 0 2px 6px rgba(0,0,0,0.2);
            transition: transform 0.32s cubic-bezier(0.34, 1.56, 0.64, 1), box-shadow 0.32s cubic-bezier(0.34, 1.56, 0.64, 1);
            min-width: 0;
            box-sizing: border-box;
            overflow-wrap: break-word;
        }
        .insight-card:hover {
            transform: translateY(-6px) scale(1.02);
            box-shadow: 0 12px 24px -4px rgba(0,0,0,0.45);
            border-color: #52525B;
        }
        .insight-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 8px;
            flex-wrap: wrap;
            margin-bottom: 6px;
        }
        .insight-tag {
            font-size: 10px;
            font-weight: 700;
            text-transform: uppercase;
            color: #A1A1AA;
            letter-spacing: 0.5px;
        }
        .risk-badge {
            font-size: 10px;
            font-weight: 700;
            padding: 2px 7px;
            border-radius: 4px;
            text-transform: uppercase;
            letter-spacing: 0.4px;
            white-space: nowrap;
        }
        .risk-critical { background-color: #7F1D1D; color: #FECACA; }
        .risk-high { background-color: #78350F; color: #FDE68A; }
        .risk-moderate { background-color: #713F12; color: #FEF08A; }
        .risk-safe { background-color: #14532D; color: #BBF7D0; }

        .insight-title {
            color: #FFFFFF;
            font-size: 13px;
            font-weight: 700;
            margin: 2px 0;
        }
        .insight-highlight {
            color: #FFFFFF;
            font-size: 15px;
            font-weight: 700;
            margin: 3px 0;
        }
        .insight-description {
            color: #A1A1AA;
            font-size: 12px;
            line-height: 1.45;
            margin: 0;
        }

        .clean-notice {
            background-color: #1E1E22;
            border: 1px solid #383840;
            border-left: 3px solid #FFFFFF;
            padding: 10px 14px;
            border-radius: 6px;
            font-size: 12px;
            color: #E4E4E7;
            margin-bottom: 16px;
        }

        /* Spring Animations */
        @keyframes bounceEntrance {
            0% { opacity: 0; transform: translateY(14px) scale(0.98); }
            65% { opacity: 1; transform: translateY(-3px) scale(1.008); }
            100% { transform: translateY(0) scale(1); }
        }
        @keyframes pulseBounce {
            0%, 100% { transform: scale(1); opacity: 1; }
            50% { transform: scale(1.35); opacity: 0.7; }
        }
    </style>
    """
else:
    # LIGHT MODE: Clean light theme with bouncy interactive animations
    theme_css = """
    <style>
        .stApp {
            background-color: #F4F7FB;
            color: #172554;
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;
        }

        /* Seamless Top Header & Toolbar Area in Light Mode */
        header[data-testid="stHeader"],
        .stAppHeader,
        div[data-testid="stHeader"],
        header[data-testid="stHeader"] > div {
            background-color: #F4F7FB !important;
            background: #F4F7FB !important;
            color: #172554 !important;
            border-bottom: 1px solid #E2E8F0 !important;
        }
        [data-testid="stToolbar"] {
            background-color: transparent !important;
            color: #172554 !important;
        }
        header[data-testid="stHeader"] button,
        header[data-testid="stHeader"] svg,
        [data-testid="stToolbar"] button,
        [data-testid="stToolbar"] svg,
        [data-testid="stActionButtonIcon"] {
            color: #172554 !important;
            fill: #172554 !important;
        }
        /* Hide unwanted top decoration strip */
        [data-testid="stDecoration"],
        div[data-testid="stDecoration"] {
            display: none !important;
            background: transparent !important;
        }

        [data-testid="stSidebar"] {
            background-color: #FFFFFF;
            border-right: 1px solid #E2E8F0;
        }
        .sidebar-brand {
            padding: 8px 0 14px 0;
            border-bottom: 1px solid #E2E8F0;
            margin-bottom: 14px;
        }
        .sidebar-title {
            font-size: 16px;
            font-weight: 800;
            color: #172554;
            letter-spacing: 0.6px;
            margin: 0;
        }
        .sidebar-subtitle {
            font-size: 11px;
            font-weight: 500;
            color: #64748B;
            margin-top: 2px;
        }
        .sidebar-section-label {
            font-size: 10px;
            font-weight: 700;
            color: #94A3B8;
            text-transform: uppercase;
            letter-spacing: 0.6px;
            margin-top: 14px;
            margin-bottom: 6px;
        }

        /* Top Header */
        .smart-header {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 8px;
            padding: 16px 24px;
            margin-bottom: 20px;
            display: flex;
            flex-direction: column;
            justify-content: center;
            box-shadow: 0 1px 3px rgba(0,0,0,0.03);
            animation: bounceEntrance 0.5s cubic-bezier(0.34, 1.56, 0.64, 1);
        }
        .header-main-title {
            color: #172554;
            font-size: 20px;
            font-weight: 800;
            letter-spacing: 0.8px;
            margin: 0;
            display: flex;
            align-items: center;
            gap: 8px;
        }
        .header-main-title .dot-indicator {
            height: 9px;
            width: 9px;
            background-color: #2563EB;
            border-radius: 50%;
            display: inline-block;
            animation: pulseBounce 2s infinite ease-in-out;
        }
        .header-subtitle {
            color: #2563EB;
            font-size: 13px;
            font-weight: 600;
            margin-top: 3px;
        }
        .header-academic-tag {
            color: #64748B;
            font-size: 12px;
            font-weight: 400;
            margin-top: 2px;
        }

        /* Bouncy KPI Cards */
        .kpi-row {
            display: grid;
            grid-template-columns: repeat(5, 1fr);
            gap: 14px;
            margin-bottom: 22px;
        }
        @media (max-width: 1024px) {
            .kpi-row { grid-template-columns: repeat(2, 1fr); }
        }
        @media (max-width: 640px) {
            .kpi-row { grid-template-columns: 1fr; }
        }
        .kpi-card {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 8px;
            padding: 14px 18px;
            box-shadow: 0 1px 3px rgba(0,0,0,0.03);
            transition: transform 0.32s cubic-bezier(0.34, 1.56, 0.64, 1), box-shadow 0.32s cubic-bezier(0.34, 1.56, 0.64, 1), border-color 0.2s ease;
            position: relative;
            cursor: pointer;
            user-select: none;
        }
        .kpi-card:hover {
            transform: translateY(-7px) scale(1.025);
            box-shadow: 0 12px 24px -4px rgba(0,0,0,0.08);
            border-color: #93C5FD;
        }
        .kpi-card:active {
            transform: translateY(-2px) scale(0.99);
        }
        .kpi-card::before {
            content: '';
            position: absolute;
            top: 0; left: 0; right: 0;
            height: 3px;
            border-top-left-radius: 8px;
            border-top-right-radius: 8px;
            background-color: #E2E8F0;
        }
        .kpi-card.blue::before { background-color: #2563EB; }
        .kpi-card.red::before { background-color: #DC2626; }
        .kpi-card.orange::before { background-color: #F59E0B; }
        .kpi-card.green::before { background-color: #16A34A; }
        .kpi-card.navy::before { background-color: #172554; }

        .kpi-label {
            font-size: 11px;
            color: #64748B;
            text-transform: uppercase;
            font-weight: 600;
            letter-spacing: 0.5px;
        }
        .kpi-value {
            font-size: 22px;
            font-weight: 700;
            color: #172554;
            margin-top: 4px;
            line-height: 1.2;
        }
        .kpi-subtext {
            font-size: 11px;
            color: #94A3B8;
            margin-top: 4px;
        }

        /* Section Subheadings */
        .section-title {
            color: #172554;
            font-size: 15px;
            font-weight: 700;
            letter-spacing: 0.3px;
            margin-top: 8px;
            margin-bottom: 12px;
            display: flex;
            align-items: center;
            gap: 6px;
        }

        /* Bouncy Insights Grid */
        .insights-grid {
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 14px;
            margin-bottom: 24px;
            width: 100%;
            box-sizing: border-box;
        }
        @media (max-width: 1024px) {
            .insights-grid { grid-template-columns: repeat(2, 1fr); }
        }
        @media (max-width: 640px) {
            .insights-grid { grid-template-columns: 1fr; }
        }
        .insight-card {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 8px;
            padding: 14px 16px;
            box-shadow: 0 1px 3px rgba(0,0,0,0.02);
            transition: transform 0.32s cubic-bezier(0.34, 1.56, 0.64, 1), box-shadow 0.32s cubic-bezier(0.34, 1.56, 0.64, 1);
            min-width: 0;
            box-sizing: border-box;
            overflow-wrap: break-word;
        }
        .insight-card:hover {
            transform: translateY(-6px) scale(1.02);
            box-shadow: 0 10px 20px -3px rgba(0,0,0,0.06);
            border-color: #CBD5E1;
        }
        .insight-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 8px;
            flex-wrap: wrap;
            margin-bottom: 6px;
        }
        .insight-tag {
            font-size: 10px;
            font-weight: 700;
            text-transform: uppercase;
            color: #64748B;
            letter-spacing: 0.5px;
        }
        .risk-badge {
            font-size: 10px;
            font-weight: 700;
            padding: 2px 7px;
            border-radius: 4px;
            text-transform: uppercase;
            letter-spacing: 0.4px;
            white-space: nowrap;
        }
        .risk-critical { background-color: #FEE2E2; color: #DC2626; }
        .risk-high { background-color: #FEF3C7; color: #D97706; }
        .risk-moderate { background-color: #FEF9C3; color: #CA8A04; }
        .risk-safe { background-color: #DCFCE7; color: #16A34A; }

        .insight-title {
            color: #172554;
            font-size: 13px;
            font-weight: 700;
            margin: 2px 0;
        }
        .insight-highlight {
            color: #2563EB;
            font-size: 15px;
            font-weight: 700;
            margin: 3px 0;
        }
        .insight-description {
            color: #64748B;
            font-size: 12px;
            line-height: 1.45;
            margin: 0;
        }

        .clean-notice {
            background-color: #EFF6FF;
            border: 1px solid #BFDBFE;
            border-left: 3px solid #2563EB;
            padding: 10px 14px;
            border-radius: 6px;
            font-size: 12px;
            color: #1E40AF;
            margin-bottom: 16px;
        }

        /* Spring Animations */
        @keyframes bounceEntrance {
            0% { opacity: 0; transform: translateY(14px) scale(0.98); }
            65% { opacity: 1; transform: translateY(-3px) scale(1.008); }
            100% { transform: translateY(0) scale(1); }
        }
        @keyframes pulseBounce {
            0%, 100% { transform: scale(1); opacity: 1; }
            50% { transform: scale(1.35); opacity: 0.75; }
        }
    </style>
    """

st.markdown(theme_css, unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# 4. FILTERING APPLICATION FUNCTION
# -----------------------------------------------------------------------------
def apply_filters(df: Optional[pd.DataFrame], is_accident: bool = False) -> Optional[pd.DataFrame]:
    """Applies active sidebar filters to the dataset independently."""
    if df is None or df.empty:
        return df

    filtered = df.copy()

    # Date filter
    if date_filter and len(date_filter) == 2 and "Date" in filtered.columns and pd.api.types.is_datetime64_any_dtype(filtered["Date"]):
        start_d, end_d = date_filter
        filtered = filtered[(filtered["Date"].dt.date >= start_d) & (filtered["Date"].dt.date <= end_d)]

    # City
    if city_filter and "City" in filtered.columns:
        filtered = filtered[filtered["City"].isin(city_filter)]

    # Road Type
    if road_filter and "Road_Type" in filtered.columns:
        filtered = filtered[filtered["Road_Type"].isin(road_filter)]

    # Weather
    if weather_filter and "Weather" in filtered.columns:
        filtered = filtered[filtered["Weather"].isin(weather_filter)]

    # Time slot
    if slot_filter and "Time_Slot" in filtered.columns:
        filtered = filtered[filtered["Time_Slot"].isin(slot_filter)]

    # Accident-specific filters
    if is_accident:
        if severity_filter and "Accident_Severity" in filtered.columns:
            filtered = filtered[filtered["Accident_Severity"].isin(severity_filter)]
        if vehicle_filter:
            v_col = "Primary_Vehicle_Type" if "Primary_Vehicle_Type" in filtered.columns else ("Vehicle_Type" if "Vehicle_Type" in filtered.columns else None)
            if v_col:
                filtered = filtered[filtered[v_col].isin(vehicle_filter)]

    return filtered

filtered_traffic = apply_filters(st.session_state.clean_traffic_df, is_accident=False)
filtered_accidents = apply_filters(st.session_state.clean_accident_df, is_accident=True)


# -----------------------------------------------------------------------------
# 5. TOP HEADER
# -----------------------------------------------------------------------------
st.markdown("""
<div class="smart-header">
    <div class="header-main-title">
        <span class="dot-indicator"></span>
        TraffIQ
    </div>
    <div class="header-subtitle">Road Safety &amp; Congestion Analytics</div>
</div>
""", unsafe_allow_html=True)

# Synthetic demonstration notice
if (st.session_state.traffic_source_name == "Built-in Synthetic Data" or 
    st.session_state.accident_source_name == "Built-in Synthetic Data"):
    st.markdown("""
    <div class="clean-notice">
        <strong>Demonstration Notice:</strong> Active metrics utilize synthetic simulation data for academic evaluation. Custom operational datasets may be uploaded anytime via the sidebar.
    </div>
    """, unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# SECTION A: OVERVIEW DASHBOARD
# -----------------------------------------------------------------------------
if section_choice == "Overview Dashboard":
    # B. KPI SECTION (5 Bouncy Cards)
    kpis = calculate_kpis(filtered_traffic, filtered_accidents)
    cas_color = "#EF4444" if dark_mode else "#DC2626"
    veh_color = "#F97316" if dark_mode else "#F59E0B"
    dens_color = "#22C55E" if dark_mode else "#16A34A"
    speed_color = "#FFFFFF" if dark_mode else "#172554"

    st.markdown(f"""
    <div class="kpi-row">
        <div class="kpi-card blue">
            <div class="kpi-label">Total Accidents</div>
            <div class="kpi-value">{kpis['total_accidents']}</div>
            <div class="kpi-subtext">Recorded collisions</div>
        </div>
        <div class="kpi-card red">
            <div class="kpi-label">Total Casualties</div>
            <div class="kpi-value" style="color: {cas_color};">{kpis['total_casualties']}</div>
            <div class="kpi-subtext">Injuries &amp; fatalities</div>
        </div>
        <div class="kpi-card orange">
            <div class="kpi-label">Vehicles Involved</div>
            <div class="kpi-value" style="color: {veh_color};">{kpis['total_vehicles_involved']}</div>
            <div class="kpi-subtext">Involved in crashes</div>
        </div>
        <div class="kpi-card green">
            <div class="kpi-label">Avg Traffic Density</div>
            <div class="kpi-value" style="color: {dens_color};">{kpis['avg_traffic_density']}</div>
            <div class="kpi-subtext">Corridor volume density</div>
        </div>
        <div class="kpi-card navy">
            <div class="kpi-label">Avg Vehicle Speed</div>
            <div class="kpi-value" style="color: {speed_color};">{kpis['avg_vehicle_speed']}</div>
            <div class="kpi-subtext">Mean flow velocity</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # C. ANALYTICS SECTION (Balanced Two-Column Layout)
    col_left, col_right = st.columns(2)
    
    with col_left:
        # Left 1: Accident Hotspot Map
        st.markdown('<div class="section-title">Accident Hotspot Map</div>', unsafe_allow_html=True)
        st.plotly_chart(viz.plot_geospatial_hotspots(filtered_accidents, is_dark=dark_mode), use_container_width=True)
        
        # Left 2: Accident Location Analysis
        st.markdown('<div class="section-title">Accident Location Analysis</div>', unsafe_allow_html=True)
        st.plotly_chart(viz.plot_top_hotspots(filtered_accidents, top_n=8, is_dark=dark_mode), use_container_width=True)

    with col_right:
        # Right 1: Accident Trends
        st.markdown('<div class="section-title">Accident Trends Over Time</div>', unsafe_allow_html=True)
        st.plotly_chart(viz.plot_accident_trends_over_time(filtered_accidents, is_dark=dark_mode), use_container_width=True)
        
        # Right 2: Traffic Congestion Trends
        st.markdown('<div class="section-title">Traffic Congestion Trends</div>', unsafe_allow_html=True)
        st.plotly_chart(viz.plot_traffic_density_by_hour(filtered_traffic, is_dark=dark_mode), use_container_width=True)

    # D. ADDITIONAL ANALYTICS
    st.markdown('<div class="section-title" style="margin-top: 24px;">Operational Diagnostics</div>', unsafe_allow_html=True)
    d_col1, d_col2 = st.columns(2)
    with d_col1:
        st.plotly_chart(viz.plot_accidents_by_hour(filtered_accidents, is_dark=dark_mode), use_container_width=True)
    with d_col2:
        st.plotly_chart(viz.plot_congestion_by_location(filtered_traffic, top_n=8, is_dark=dark_mode), use_container_width=True)

    d_col3, d_col4 = st.columns(2)
    with d_col3:
        st.plotly_chart(viz.plot_accident_severity_distribution(filtered_accidents, is_dark=dark_mode), use_container_width=True)
    with d_col4:
        st.plotly_chart(viz.plot_severity_by_location(filtered_accidents, top_n=8, is_dark=dark_mode), use_container_width=True)

    # E. KEY ANALYTICAL INSIGHTS SECTION (Calculated Dynamically)
    st.markdown('<div class="section-title" style="margin-top: 24px;">Key Analytical Insights</div>', unsafe_allow_html=True)
    dynamic_insights = compute_key_analytical_insights(filtered_traffic, filtered_accidents)

    if dynamic_insights:
        risk_class_map = {
            "Critical Risk": "risk-critical",
            "High Risk": "risk-high",
            "Moderate Risk": "risk-moderate",
            "Safe": "risk-safe"
        }
        
        cards_html = []
        for ins in dynamic_insights:
            badge_cls = risk_class_map.get(ins["risk_level"], "risk-moderate")
            hl_color = "#FFFFFF" if dark_mode else "#2563EB"
            cards_html.append(
                f'<div class="insight-card">'
                f'<div class="insight-header">'
                f'<span class="insight-tag">{ins["tag"]}</span>'
                f'<span class="risk-badge {badge_cls}">{ins["risk_level"]}</span>'
                f'</div>'
                f'<div class="insight-title">{ins["title"]}</div>'
                f'<div class="insight-highlight" style="color: {hl_color};">{ins["highlight"]}</div>'
                f'<p class="insight-description">{ins["description"]}</p>'
                f'</div>'
            )
        insight_html = f'<div class="insights-grid">{"".join(cards_html)}</div>'
        st.markdown(insight_html, unsafe_allow_html=True)
    else:
        st.info("Insufficient records in the active filter selection to generate analytical insights.")


# -----------------------------------------------------------------------------
# SECTION B: TRAFFIC CONGESTION ANALYSIS
# -----------------------------------------------------------------------------
elif section_choice == "Traffic Congestion Analysis":
    st.markdown('<div class="section-title">Traffic Congestion &amp; Velocity Dynamics</div>', unsafe_allow_html=True)
    
    if filtered_traffic is None or filtered_traffic.empty:
        st.warning("No traffic congestion records are available under current filter settings.")
    else:
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(viz.plot_traffic_density_by_hour(filtered_traffic, is_dark=dark_mode), use_container_width=True)
        with c2:
            st.plotly_chart(viz.plot_congestion_by_location(filtered_traffic, top_n=10, is_dark=dark_mode), use_container_width=True)

        c3, c4 = st.columns(2)
        with c3:
            st.plotly_chart(viz.plot_traffic_density_by_day(filtered_traffic, is_dark=dark_mode), use_container_width=True)
        with c4:
            st.plotly_chart(viz.plot_traffic_density_heatmap(filtered_traffic, is_dark=dark_mode), use_container_width=True)

        c5, c6 = st.columns(2)
        with c5:
            st.plotly_chart(viz.plot_average_speed_by_location(filtered_traffic, top_n=10, is_dark=dark_mode), use_container_width=True)
        with c6:
            st.plotly_chart(viz.plot_congestion_distribution(filtered_traffic, is_dark=dark_mode), use_container_width=True)


# -----------------------------------------------------------------------------
# SECTION C: ROAD ACCIDENT ANALYSIS
# -----------------------------------------------------------------------------
elif section_choice == "Road Accident Analysis":
    st.markdown('<div class="section-title">Road Collision Distribution &amp; Environmental Factors</div>', unsafe_allow_html=True)
    
    if filtered_accidents is None or filtered_accidents.empty:
        st.warning("No road accident records are available under current filter settings.")
    else:
        r1_c1, r1_c2 = st.columns(2)
        with r1_c1:
            st.plotly_chart(viz.plot_accident_trends_over_time(filtered_accidents, is_dark=dark_mode), use_container_width=True)
        with r1_c2:
            st.plotly_chart(viz.plot_accident_severity_distribution(filtered_accidents, is_dark=dark_mode), use_container_width=True)

        r2_c1, r2_c2 = st.columns(2)
        with r2_c1:
            st.plotly_chart(viz.plot_accidents_by_hour(filtered_accidents, is_dark=dark_mode), use_container_width=True)
        with r2_c2:
            st.plotly_chart(viz.plot_accidents_by_day_of_week(filtered_accidents, is_dark=dark_mode), use_container_width=True)

        r3_c1, r3_c2 = st.columns(2)
        with r3_c1:
            st.plotly_chart(viz.plot_accidents_by_weather(filtered_accidents, is_dark=dark_mode), use_container_width=True)
        with r3_c2:
            st.plotly_chart(viz.plot_accidents_by_road_type(filtered_accidents, is_dark=dark_mode), use_container_width=True)

        r4_c1, r4_c2 = st.columns(2)
        with r4_c1:
            st.plotly_chart(viz.plot_accidents_by_vehicle_type(filtered_accidents, is_dark=dark_mode), use_container_width=True)
        with r4_c2:
            st.plotly_chart(viz.plot_casualties_by_severity(filtered_accidents, is_dark=dark_mode), use_container_width=True)


# -----------------------------------------------------------------------------
# SECTION D: ACCIDENT HOTSPOT ANALYSIS
# -----------------------------------------------------------------------------
elif section_choice == "Accident Hotspot Analysis":
    st.markdown('<div class="section-title">Geospatial Blackspot &amp; Cluster Analysis</div>', unsafe_allow_html=True)
    
    if filtered_accidents is None or filtered_accidents.empty:
        st.warning("No road accident records are available under current filter settings.")
    else:
        show_density_layer = st.checkbox(
            "Show Geographic Density Heatmap Layer",
            value=False,
            key="hotspot_density_toggle",
            help="Overlays a density heatmap computed from actual accident coordinates to highlight high-concentration areas."
        )
        st.plotly_chart(
            viz.plot_geospatial_hotspots(
                filtered_accidents,
                is_dark=dark_mode,
                show_density_heatmap=show_density_layer
            ),
            use_container_width=True
        )

        h_col1, h_col2 = st.columns(2)
        with h_col1:
            st.plotly_chart(viz.plot_top_hotspots(filtered_accidents, top_n=10, is_dark=dark_mode), use_container_width=True)
        with h_col2:
            st.plotly_chart(viz.plot_accidents_by_city(filtered_accidents, is_dark=dark_mode), use_container_width=True)

        st.plotly_chart(viz.plot_severity_by_location(filtered_accidents, top_n=10, is_dark=dark_mode), use_container_width=True)


# -----------------------------------------------------------------------------
# SECTION E: STATISTICAL ANALYSIS
# -----------------------------------------------------------------------------
elif section_choice == "Statistical Analysis":
    st.markdown('<div class="section-title">Descriptive Statistics &amp; Variable Distributions</div>', unsafe_allow_html=True)
    
    stat_dataset_choice = st.radio("Select Target Dataset", ["Road Accidents Dataset", "Traffic Congestion Dataset"], horizontal=True)
    target_df = filtered_accidents if stat_dataset_choice == "Road Accidents Dataset" else filtered_traffic

    if target_df is None or target_df.empty:
        st.warning("Selected dataset is currently empty.")
    else:
        st.markdown("##### Descriptive Statistical Summary")
        stats_table = compute_descriptive_stats(target_df)
        if not stats_table.empty:
            st.dataframe(stats_table, use_container_width=True)
        else:
            st.info("No continuous numerical attributes detected for summary statistics.")

        # Correlation Heatmap
        st.markdown("##### Pearson Correlation Matrix")
        corr_matrix, corr_msg = compute_correlation_matrix(target_df)
        if corr_matrix is not None:
            st.plotly_chart(viz.plot_correlation_heatmap(corr_matrix, is_dark=dark_mode), use_container_width=True)
        else:
            st.info(corr_msg or "Correlation cannot be computed.")

        # Distribution viewer with boxplot
        st.markdown("##### Feature Distribution &amp; Outlier Detection")
        num_cols = list(target_df.select_dtypes(include=[np.number]).columns)
        num_cols = [c for c in num_cols if c not in ["Accident_ID", "Record_ID", "Latitude", "Longitude", "Year"]]
        if num_cols:
            selected_num = st.selectbox("Select Numerical Feature", num_cols)
            st.plotly_chart(viz.plot_numerical_distributions(target_df, selected_num, is_dark=dark_mode), use_container_width=True)

        st.markdown("---")
        # Aggregated comparison between Traffic and Accidents
        st.markdown("##### Cross-Analysis: Traffic Density vs. Accident Frequency")
        merged_cross, corr_val, cross_text = cross_analyze_traffic_and_accidents(filtered_traffic, filtered_accidents)
        
        if merged_cross is not None:
            st.plotly_chart(viz.plot_traffic_vs_accidents_scatter(merged_cross, corr_val, is_dark=dark_mode), use_container_width=True)
            
            notice_style = "border-left-color: #EF4444; color: #FCA5A5; background-color: #1E1E22; border: 1px solid #383840;" if dark_mode else "border-left-color: #DC2626; color: #991B1B; background-color: #FEF2F2;"
            st.markdown(f"""
            <div class="clean-notice" style="{notice_style}">
                <strong>Statistical Advisory:</strong><br>{cross_text}
            </div>
            """, unsafe_allow_html=True)
        else:
            st.info(cross_text)


# -----------------------------------------------------------------------------
# SECTION G: DATASET EXPLORER
# -----------------------------------------------------------------------------
elif section_choice == "Dataset Explorer":
    st.markdown('<div class="section-title">Data Ingestion Audit &amp; Schema Inspector</div>', unsafe_allow_html=True)
    
    explore_choice = st.radio("Dataset to Inspect", ["Traffic Congestion (Dataset A)", "Road Accidents (Dataset B)"], horizontal=True)
    
    is_acc = (explore_choice == "Road Accidents (Dataset B)")
    raw_inspect = st.session_state.raw_accident_df if is_acc else st.session_state.raw_traffic_df
    clean_inspect = st.session_state.clean_accident_df if is_acc else st.session_state.clean_traffic_df
    col_map = st.session_state.accident_map if is_acc else st.session_state.traffic_map

    if clean_inspect is None or clean_inspect.empty:
        st.warning("Selected dataset is not currently loaded.")
    else:
        col_m1, col_m2, col_m3, col_m4 = st.columns(4)
        col_m1.metric("Total Records", f"{len(clean_inspect):,}")
        col_m2.metric("Total Attributes", f"{clean_inspect.shape[1]}")
        col_m3.metric("Missing Cells", f"{clean_inspect.isna().sum().sum()}")
        col_m4.metric("Memory Footprint", f"{clean_inspect.memory_usage().sum() / 1024:.1f} KB")

        st.markdown("##### Cleaned Dataset Preview")
        view_mode = st.radio("Preview Window", ["Head (First 10)", "Tail (Last 10)", "Random Sample (10)"], horizontal=True)
        if view_mode == "Head (First 10)":
            st.dataframe(clean_inspect.head(10), use_container_width=True)
        elif view_mode == "Tail (Last 10)":
            st.dataframe(clean_inspect.tail(10), use_container_width=True)
        else:
            sample_size = min(10, len(clean_inspect))
            st.dataframe(clean_inspect.sample(sample_size), use_container_width=True)

        st.markdown("##### Schema &amp; Data Quality Summary")
        schema_data = []
        for col in clean_inspect.columns:
            missing_count = int(clean_inspect[col].isna().sum())
            missing_pct = (missing_count / len(clean_inspect)) * 100
            schema_data.append({
                "Attribute": col,
                "Data Type": str(clean_inspect[col].dtype),
                "Non-Null Count": len(clean_inspect) - missing_count,
                "Missing Count": missing_count,
                "Missing (%)": f"{missing_pct:.2f}%",
                "Unique Values": clean_inspect[col].nunique()
            })
        st.dataframe(pd.DataFrame(schema_data), use_container_width=True)

        csv_buffer = clean_inspect.to_csv(index=False).encode('utf-8')
        file_label = "cleaned_accident_data.csv" if is_acc else "cleaned_traffic_data.csv"
        st.download_button(
            label=f"Download Cleaned {explore_choice} as CSV",
            data=csv_buffer,
            file_name=file_label,
            mime="text/csv"
        )
