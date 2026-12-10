# 🚦 TraffIQ
### Smart City Traffic & Accident Analytics

**TraffIQ** is an interactive traffic congestion and road accident analysis dashboard developed using Python and Streamlit. It helps users explore traffic patterns, understand road accident trends, identify accident hotspots, and examine statistical relationships through interactive visualizations.

The application brings traffic monitoring, accident analysis, geospatial visualization, and statistical interpretation together in a unified dashboard.

---

## 📌 Project Overview

Urban traffic congestion and road accidents are important challenges for modern cities. Understanding when congestion occurs, where accidents are concentrated, and which factors are associated with road safety can help support better transportation planning.

TraffIQ provides a data-driven platform for exploring these patterns through interactive charts, statistical summaries, geographical maps, and dataset exploration tools.

The project focuses on:

- Traffic congestion analysis.
- Road accident pattern analysis.
- Accident severity and casualty analysis.
- Geographical accident hotspot visualization.
- Statistical analysis and correlation.
- Interactive data exploration.

**Important:** The project currently uses synthetic demonstration datasets for academic testing and visualization. The results should not be interpreted as actual traffic statistics or official road accident records.

---

## 🎯 Project Objectives

1. Analyze traffic density and vehicle movement patterns.
2. Identify peak traffic hours and congestion-prone locations.
3. Examine road accident frequency and severity.
4. Understand accident patterns across different weather conditions, road types, and vehicle categories.
5. Visualize accident locations using interactive geospatial maps.
6. Explore statistical relationships between traffic and accident-related variables.
7. Present analytical findings through an interactive and user-friendly dashboard.

---

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | Interactive dashboard and user interface |
| Pandas | Data loading, manipulation, and analysis |
| NumPy | Numerical operations and calculations |
| Plotly | Interactive charts and geographical visualizations |
| Matplotlib | Data visualization support |
| Seaborn | Statistical visualization support |
| Statsmodels | Statistical analysis and regression |
| SciPy | Scientific and statistical computations |
| OpenPyXL | Excel file support |

---

## 📂 Project Structure

```text
TraffIQ/
│
├── .streamlit/
│   └── config.toml
│
├── data/
│   ├── sample_traffic_data.csv
│   └── sample_accident_data.csv
│
├── app.py
├── analysis.py
├── data_cleaning.py
├── data_loader.py
├── visualizations.py
├── generate_sample_data.py
│
├── requirements.txt
└── README.md
```

### Main Files

| File | Description |
|---|---|
| `app.py` | Main Streamlit application and dashboard interface |
| `analysis.py` | Statistical calculations, analytical summaries, and correlation analysis |
| `data_cleaning.py` | Data preprocessing and cleaning operations |
| `data_loader.py` | Dataset loading and column handling |
| `visualizations.py` | Interactive charts and geospatial visualizations |
| `generate_sample_data.py` | Generates synthetic traffic and accident datasets |
| `requirements.txt` | Python dependencies |
| `README.md` | Project documentation |

---

## 📊 Dataset Description

TraffIQ works with two primary datasets.

### 1. Traffic Congestion Dataset

The traffic dataset contains information about traffic conditions across different locations and observation times.

Important columns include:

| Column | Description |
|---|---|
| Record_ID | Unique traffic record identifier |
| Date | Date of observation |
| Time | Time of observation |
| City | City associated with the record |
| Location | Road or traffic observation location |
| Road_Type | Type of road |
| Weather | Weather conditions |
| Traffic_Density | Recorded traffic density |
| Average_Speed | Average vehicle speed |
| Vehicle_Count | Number of vehicles |
| Congestion_Level | Low, Moderate, or High |

### 2. Road Accident Dataset

The accident dataset contains information about road accidents, their severity, involved vehicles, and geographical locations.

Important columns include:

| Column | Description |
|---|---|
| Accident_ID | Unique accident identifier |
| Date | Accident date |
| Time | Accident time |
| City | City associated with the accident |
| Location | Accident location |
| Road_Type | Type of road |
| Weather | Weather conditions |
| Primary_Vehicle_Type | Main vehicle involved |
| Vehicles_Involved | Number of vehicles involved |
| Accident_Severity | Slight, Serious, or Fatal |
| Casualties | Number of casualties |
| Latitude | Geographic latitude |
| Longitude | Geographic longitude |

### Dataset Source and Limitations

The included datasets are synthetic demonstration data generated using Python.

They are designed to demonstrate data cleaning, visualization, statistical analysis, and dashboard functionality.

They do not represent verified real-world accident reports or official traffic measurements.

The project also includes a data generation script that can produce additional synthetic records for testing.

---

## 🧹 Data Preprocessing

Before analysis, the application uses data loading and cleaning operations to prepare the datasets.

The preprocessing workflow includes:

- Loading CSV datasets using Pandas.
- Handling missing and invalid values.
- Converting date and time fields.
- Standardizing categorical values.
- Processing numerical columns.
- Preparing geographical coordinates for mapping.
- Creating derived time-based information for analysis.

These operations help maintain consistency and improve the reliability of the visualizations.

---

## 🖥️ Dashboard Features

TraffIQ provides several interactive analytical sections.

### 1. Overview Dashboard

The Overview section provides a summarized view of traffic and road accident information.

It includes:

- Key performance indicators (KPIs).
- Total accident records.
- Casualty information.
- Vehicle involvement statistics.
- Average traffic density.
- Average vehicle speed.
- Accident and congestion summaries.
- High-level analytical visualizations.

### 2. Traffic Analysis

This section focuses on understanding traffic congestion patterns.

It supports:

- Hourly traffic density analysis.
- Congestion comparison across locations.
- Traffic patterns across different days.
- Day-versus-hour heatmap analysis.
- Average vehicle speed comparisons.
- Congestion-level distribution.
- Identification of high-congestion locations.

### 3. Accident Analysis

This section explores road accident patterns and characteristics.

It includes:

- Accident frequency analysis.
- Accident severity distribution.
- Hourly accident trends.
- Day-wise accident comparisons.
- Weather-based accident analysis.
- Road-type comparisons.
- Vehicle category analysis.
- Casualty analysis.

### 4. Accident Hotspot Analysis

The hotspot section provides geographical insights into accident locations.

Features include:

- Interactive accident location map.
- OpenStreetMap base layer.
- Accident markers based on severity.
- Marker sizes representing casualty counts.
- Optional geographical density heatmap.
- Accident location comparisons.
- Identification of locations with higher accident frequencies.

#### Geospatial Mapping

The application uses geographical coordinates in:

- **Input coordinate system:** WGS84 (EPSG:4326).
- **Map visualization projection:** Web Mercator (EPSG:3857).
- **Base map:** OpenStreetMap.

Web Mercator is commonly used for interactive street maps because it supports map tiles, zooming, and panning.

Plotly handles the geographical rendering of the supplied latitude and longitude coordinates.

The map is intended for visualization, not precise geographical area or distance calculations.

**Note:** Since the current coordinates are synthetic, the displayed accident hotspots are demonstration locations rather than verified real-world accident blackspots.

### 5. Statistical Analysis

This section provides statistical tools for understanding the datasets.

It includes:

- Descriptive statistical summaries.
- Mean, median, and mode.
- Variance and standard deviation.
- Minimum and maximum values.
- Quartiles and interquartile range.
- Pearson correlation analysis.
- Correlation heatmaps.
- Distribution and outlier exploration.
- Traffic and accident cross-analysis.
- Ordinary Least Squares (OLS) regression analysis.

Statistical relationships are presented for exploration and interpretation.

Correlation does not necessarily imply causation.

### 6. Dataset Explorer

The Dataset Explorer provides access to the underlying datasets.

It allows users to:

- Inspect traffic records.
- Inspect accident records.
- Explore dataset columns.
- Examine data distributions.
- Apply available filters.
- Review processed data.

---

## ⚙️ Installation and Setup

### Prerequisites

Install the following before running the application:

- Python 3.9 or later.
- Visual Studio Code, Antigravity IDE, or another Python editor.
- pip package manager.

### Step 1: Download or Clone the Project

Download the project and extract it to your preferred directory.

### Step 2: Open the Project Folder

Open the project folder in VS Code or Antigravity IDE.

### Step 3: Create a Virtual Environment

Open the terminal and execute:

```powershell
python -m venv venv
```

Activate the environment:

```powershell
.\venv\Scripts\activate
```

### Step 4: Install Dependencies

Run:

```powershell
python -m pip install -r requirements.txt
```

### Step 5: Run the Application

Execute:

```powershell
python -m streamlit run app.py
```

Streamlit will start the application and open it in your default web browser.

If it does not open automatically, visit:

```text
http://localhost:8501
```

---

## 📁 Generating Additional Sample Data

TraffIQ includes a Python script for generating synthetic demonstration datasets.

To generate new datasets, run:

```powershell
python generate_sample_data.py
```

The script generates:

- `data/sample_traffic_data.csv`
- `data/sample_accident_data.csv`

The generator uses configurable record counts and a random seed, allowing additional demonstration datasets to be created.

**Warning:** Running the generator replaces the existing sample CSV files in the data directory. Keep backups if you want to preserve your current datasets.

---

## 📈 Statistical Concepts Used

The project demonstrates several important concepts from statistics and data analysis:

| Concept | Application |
|---|---|
| Mean | Average traffic density and speed |
| Median | Central value of numerical observations |
| Mode | Most frequently occurring value |
| Standard Deviation | Variation in numerical observations |
| Variance | Measurement of data dispersion |
| IQR | Identification of potential outliers |
| Pearson Correlation | Linear relationship between numerical variables |
| OLS Regression | Exploration of relationships between variables |
| Time-Series Analysis | Examination of changes across time |

These techniques support descriptive and exploratory analysis rather than establishing causal relationships.

---

## ⚠️ Project Limitations

The following limitations should be considered when interpreting results:

1. The current datasets contain synthetic demonstration records.
2. Accident locations do not represent verified real-world blackspots.
3. Statistical relationships depend on the generated dataset.
4. Accident frequency alone does not establish accident risk.
5. Accurate accident-rate calculations require exposure information, such as traffic volume or vehicle kilometres travelled.
6. Correlation and regression results do not independently establish causation.
7. The geographical map is intended for visualization rather than precise distance or area measurement.

---

## 🚀 Future Scope

Possible improvements include:

- Integration with verified government traffic and accident datasets.
- Real-time traffic data integration.
- GPS-based traffic monitoring.
- Machine learning models for congestion forecasting.
- Accident risk estimation using validated historical data.
- Advanced geographical hotspot analysis.
- Automated analytical reporting.
- Desktop application packaging for Windows.
- Deployment to a cloud hosting platform.

---

## 🎓 Project Information

**Project Name:** TraffIQ

**Tagline:** Smart City Traffic & Accident Analytics

**Application Type:** Interactive Data Analytics Dashboard

**Domain:** Data Science and Data Visualization

**Primary Framework:** Python and Streamlit

**Project Focus:** Traffic Congestion and Road Accident Analysis

---

## 📝 Conclusion

TraffIQ demonstrates how Python-based data analytics and interactive visualization can be used to explore urban traffic congestion and road accident patterns.

By combining data preprocessing, statistical techniques, geographical visualization, and an interactive dashboard, the project provides a unified platform for understanding transportation-related data.

The project also demonstrates practical applications of Python, Pandas, NumPy, Plotly, Streamlit, and statistical analysis in a real-world-inspired analytical scenario.

**TraffIQ — Turning Traffic Data into Meaningful Insights.**
