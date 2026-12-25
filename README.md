# Pattern Mining and Profiling of Supply Routes by Food-Loss Profile with Spark MLlib

**Domain:** Agriculture and Logistics | **SDG Alignment:** SDG 2: Zero Hunger

This project builds an end-to-end Big Data and Machine Learning pipeline using **PySpark**, **Spark MLlib** (K-Means & FP-Growth), and **Streamlit** to profile agricultural supply routes by food-loss risk, discover high-loss conditions, compute degree-hours, Q10 shelf-life used, economic loss, and data confidence, and recommend route-specific improvements.

---

## Folder Structure

```text
food-loss-supply-route/
├── .streamlit/
│   └── config.toml                # Clean agriculture Streamlit theme
├── config/
│   ├── project_config.json        # Environment, Spark, and folder settings
│   ├── commodities_config.json    # Safe temp, chilling limits, Q10, shelf-life rules
│   └── risk_config.json           # Risk weights, bands, confidence rules, intervention costs
├── data/
│   ├── raw/                       # Raw FAO, Agmarknet, sensor, synthetic, and uploaded CSVs
│   ├── processed/                 # Cleaned Parquet datasets, summaries, and dashboard CSVs
│   ├── quarantine/                # Rejected rows with quality failure reasons
│   ├── sample/                    # 50-row sample CSV & actual trip upload template
│   └── interventions/             # Intervention tracker CSV
├── dashboard/
│   ├── app.py                     # 14-page Streamlit dashboard (reads saved outputs only)
│   ├── data_loader.py             # Cached CSV/JSON readers & chart helpers
│   ├── pages_core.py              # Pages 1-7
│   └── pages_insights.py          # Pages 8-14
├── hadoop/
│   └── bin/                       # Windows winutils.exe and hadoop.dll
├── logs/                          # Phase execution logs
├── models/
│   ├── kmeans/                    # Saved Spark MLlib K-Means PipelineModel
│   └── fpgrowth/                  # Saved Spark MLlib FP-Growth Model
├── src/                           # Modular Spark ingestion, ML, risk, simulation, and run_all.py
├── tests/                         # Phase tests + test_end_to_end.py
├── DATA_SOURCES.md                # Data provenance, join rules, and real download steps
├── README.md
└── requirements.txt               # Pinned Python 3.11 + PySpark 3.5 + PyArrow 18.1 dependencies
```

---

## Windows Environment Setup

### Prerequisites
1. **Python 3.11** (64-bit) — installed via Python Install Manager (`py -3.11`).
2. **Java 17** (Eclipse Adoptium JDK 17) with `JAVA_HOME` configured.
3. **Windows Hadoop binaries** (`winutils.exe` and `hadoop.dll` for Hadoop 3.3.5) inside `hadoop\bin\`.

### Setup Commands (Windows PowerShell)

```powershell
# 1. Create and activate Python 3.11 virtual environment
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install pinned dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt
```

---

## Running the Project (Windows PowerShell)

### 1. Run the Complete Offline Spark MLlib Pipeline (Phases 2–9)
```powershell
Set-Location C:\Users\DELL\.gemini\antigravity\scratch\food-loss-supply-route
.\.venv\Scripts\python.exe src\run_all.py
```

### 2. Launch the 14-Page Streamlit Dashboard
The dashboard loads saved CSV/JSON outputs and does **not** rerun Spark when browsing pages:
```powershell
Set-Location C:\Users\DELL\.gemini\antigravity\scratch\food-loss-supply-route
.\.venv\Scripts\python.exe -m streamlit run dashboard\app.py
```
Open `http://localhost:8501` in your browser.

### 3. Run the End-to-End Test Suite
```powershell
Set-Location C:\Users\DELL\.gemini\antigravity\scratch\food-loss-supply-route
.\.venv\Scripts\python.exe tests\test_end_to_end.py
```

### 4. Adding Real Data
See [DATA_SOURCES.md](file:///C:/Users/DELL/.gemini/antigravity/scratch/food-loss-supply-route/DATA_SOURCES.md) for official download steps for FAO FLW, Agmarknet, and real sensor/trip CSV uploads, or upload a real CSV directly on **Page 2 (Data Explorer & Quality)** and re-run `src\run_all.py`.
