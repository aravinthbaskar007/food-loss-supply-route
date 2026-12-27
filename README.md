# Pattern Mining and Profiling of Supply Routes by Food-Loss Profile with Spark MLlib

**Domain:** Agriculture and Logistics | **SDG Alignment:** SDG 2: Zero Hunger

This project builds an end-to-end Big Data and Machine Learning pipeline using **PySpark**, **Spark MLlib** (K-Means & FP-Growth), and **Streamlit** to profile agricultural supply routes by food-loss risk, discover high-loss patterns, compute degree-hours, Q10 shelf-life used (with chilling-risk incomplete flags), economic loss, and non-probabilistic data confidence, and deliver a dark-green 14-page interactive dashboard.

---

## Folder Structure

```text
food-loss-supply-route/
├── .streamlit/
│   └── config.toml                # Green & white Streamlit theme
├── config/
│   ├── project_config.json        # Environment, Spark, quality & folder settings
│   ├── commodities_config.json    # Commodity limits, separate cold/ambient onion, Q10 placeholders
│   └── risk_config.json           # Risk weights, bands, confidence deductions, intervention costs
├── data/
│   ├── raw/                       # Raw FAO, Agmarknet, sensor, synthetic, and uploaded CSVs
│   ├── processed/                 # Cleaned Parquet datasets, summaries, and dashboard CSVs
│   ├── quarantine/                # Rejected rows with quality failure reasons
│   ├── sample/                    # 50-row sample CSV & upload templates
│   └── interventions/             # CSV Intervention tracker
├── dashboard/
│   ├── app.py                     # 14-page grouped dark-green sidebar app + Run pipeline button
│   ├── data_loader.py             # Cached CSV/JSON readers, provenance badges & chart helpers
│   ├── pages_core.py              # Pages 1-7 (Overview through 3-way What-If)
│   └── pages_insights.py          # Pages 8-14 (Seasonal through Renormalized Model Trust)
├── hadoop/
│   └── bin/                       # Windows winutils.exe and hadoop.dll
├── logs/                          # Phase execution logs
├── models/
│   ├── kmeans/                    # Saved Spark MLlib K-Means PipelineModel
│   └── fpgrowth/                  # Saved Spark MLlib FP-Growth Model
├── src/                           # Modular Spark ingestion, ML, risk, simulation, and run_all.py
├── tests/                         # Phase tests, end-to-end suite, and unittest + AppTest suite
├── DATA_SOURCES.md                # Data provenance, strict join rules, and download steps
├── DEMO_SCRIPT.md                 # Viva demonstration guide
├── REPORT.md                      # Final project report with verified citations & observed metrics
├── render.yaml                    # Render Blueprint for Streamlit deployment
└── requirements.txt               # Pinned Python 3.11 + PySpark 3.5 + PyArrow 18.1 dependencies
```

---

## Windows Setup & Run Commands (PowerShell)

### 1. Run the Complete Offline Spark MLlib Pipeline (Phases 2–9)
```powershell
Set-Location C:\Users\DELL\.gemini\antigravity\scratch\food-loss-supply-route
.\.venv\Scripts\python.exe src\run_all.py
```

### 2. Launch the 14-Page Streamlit Dashboard
The dashboard loads saved CSV/JSON outputs without rerunning Spark automatically. You can click **🚀 Run pipeline** inside the dark-green sidebar or on Page 2 whenever you upload CSVs or edit configs:
```powershell
Set-Location C:\Users\DELL\.gemini\antigravity\scratch\food-loss-supply-route
.\.venv\Scripts\python.exe -m streamlit run dashboard\app.py
```
Open `http://localhost:8501` in your browser.

### 3. Run the Comprehensive `unittest` + `AppTest` Upgrade Suite
```powershell
Set-Location C:\Users\DELL\.gemini\antigravity\scratch\food-loss-supply-route
.\.venv\Scripts\python.exe -m unittest tests\test_upgrade_unittest.py -v
```

### 4. Run Full End-to-End Pipeline & HTTP Test Suite
```powershell
Set-Location C:\Users\DELL\.gemini\antigravity\scratch\food-loss-supply-route
.\.venv\Scripts\python.exe tests\test_end_to_end.py
```
