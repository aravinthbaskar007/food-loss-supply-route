# Final Project Report

**Title:** Pattern Mining and Profiling of Supply Routes by Food-Loss Profile with Spark MLlib  
**Domain:** Agriculture and Logistics | **SDG Alignment:** SDG 2: Zero Hunger (and contributes to SDG 12.3.1 Food Loss reduction)  
**Technology Stack:** Python 3.11.9, PySpark 3.5.5 (Spark local mode on Windows with Java 17.0.21.1 + Hadoop 3.3.5 `winutils`), Spark MLlib, Pandas, NumPy, PyArrow, Matplotlib, Streamlit, CSV, Parquet.

---

## 1. Abstract

Post-harvest losses of perishable fruits and vegetables during transport and storage reduce farmer income and threaten food security. This project implements a working, modular Big Data and Machine Learning system in **PySpark 3.5.5** and **Spark MLlib** to profile agricultural supply routes (`150` corridors across `6` commodity classes) by food-loss behavior, discover frequent co-occurring risk conditions, quantify thermal stress and shelf-life consumption, score route and trip risk transparently, estimate economic losses, and provide explainable route-specific recommendations inside a 14-page **Streamlit** dashboard.

Because large-scale trip-level telemetry across Indian corridors was not publicly available in a single uniform table, the pipeline strictly separates reference datasets (**FAO Food Loss and Waste Database**, `33,800` input records summarized into `12` reference range rows) from a deterministic, noise-injected **synthetic fallback dataset** (`10,000` trips across `150` routes and `24` months from `2024-01-01` to `2025-12-31`, plus `30,000` sensor rows generated with `seed=42`). Using Spark MLlib, route-commodity pairs (`900` rows) are clustered with **K-Means** (`k=6`, Silhouette `0.3928`, WSSSE `7236.2646`) **without** inputting Risk Score, while **FP-Growth** (`minSupport=0.04`, `minConfidence=0.35`) extracts `119` rules targeting `consequent=['loss=high']` with `lift > 1.0`. Combined with a weighted risk formula (`R`), non-probabilistic Data Confidence score (`0–100`), non-destructive Quality Gate & IQR/Z-score anomaly flagging (`589` flagged, `0` deleted), `±20%` sensitivity analysis, 90-day monitoring, economic priority ranking, and a CSV intervention tracker, the system provides an end-to-end decision-support prototype while strictly labeling `Synthetic` and `Simulated` provenance everywhere.

---

## 2. Problem Statement

Fresh agricultural produce (such as tomato, mango, banana, onion, and potato) experiences substantial spoilage between farm dispatch and wholesale arrival due to:
1. **Temperature abuse and delayed transit** above commodity-specific post-harvest thresholds.
2. **Lack of route-level visibility** combining storage mode, trip duration overruns, and historical corridor loss.
3. **Fragmented data sources** where national survey estimates (e.g., FAO studies), mandi prices (Agmarknet), and vehicle logs reside in incompatible schemas and units.
4. **Black-box scores without explanations or trust metrics**, which make logistics operators reluctant to act or misinterpret simulated risk reductions as guaranteed food saved.

There is a need for an explainable, provenance-aware Big Data pipeline that unifies cleaning, thermal post-harvest metrics, distributed clustering/pattern mining, risk scoring, and what-if simulation without overstating data certainty.

---

## 3. Objectives

1. **Build a Windows-compatible PySpark + Parquet pipeline** using explicit schemas and strict non-forced joins (`Agmarknet` on commodity/market/date only; sensor logs on `Trip_ID` or `(Facility_ID, Time_Window)` only).
2. **Enforce a non-destructive Quality Gate & Anomaly Detector** (`IQR = 1.5` and `|Z| > 3.0`) that quarantines invalid rows with reasons while keeping anomalous clean rows flagged rather than deleted.
3. **Engineer post-harvest thermal & economic metrics**, including Degree-Hours (`max(0, T - Tmax, Tmin - T) * hours`), `Q10` Shelf-Life Used % above chilling limits, Lost KG, and Estimated Value Lost (`Modal_Price / 100`).
4. **Train Spark MLlib K-Means and FP-Growth models**, excluding Risk Score from K-Means features, naming clusters from observed feature averages, and keeping FP-Growth rules with `consequent=loss=high` and `lift > 1.0`.
5. **Compute an explainable Risk Score (`0–100`) and Data Confidence Score (`0–100`)**, verify `±20%` weight sensitivity and multi-seed cluster stability, and log real-time vs. demonstration alerts.
6. **Generate explainable route-specific recommendations**, economic priority budgets (Index per Rupee), observational before/after intervention logs, 90-day trend monitoring, and an interactive **14-page Streamlit dashboard** reading saved outputs without rerunning Spark.

---

## 4. Literature Survey (Verified Sources)

The following real, verified references inform this system's data rules, post-harvest modeling, and Spark MLlib design:

1. **Food Loss Evidence & Measurement (FAO, n.d.; FAO, 2019; NABCONS, 2022):**
   - FAO (2019), *The State of Food and Agriculture 2019: Moving Forward on Food Loss and Waste Reduction* (`ISBN 978-92-5-131789-1`, https://www.fao.org/interactive/state-of-food-agriculture/2019/en), reports roughly 14% global food loss from post-harvest up to retail and highlights targeting critical loss points.
   - FAO's *Food Loss and Waste Database* (https://www.fao.org/platform-food-loss-waste/flw-data/en/) and *Food Loss Measurement Methodology* (https://www.fao.org/platform-food-loss-waste/food-loss/food-loss-measurement/en) compile study-level evidence rather than uniform truck-level observations, motivating this project's rule to keep FAO figures strictly as reference context and retain provenance labels (`Actual` vs. `Synthetic`).
   - NABCONS (2022), *Study to Determine Post Harvest Losses of Agri Produce in India* (Ministry of Food Processing Industries summary at https://pib.gov.in/PressReleasePage.aspx?PRID=2151371), reports national ranges around `6.02–15.05%` for fruits and `4.87–11.61%` for vegetables, providing national sanity context alongside FAO data.

2. **Agricultural Prices & Environmental Context (MoAFW India; NASA POWER):**
   - Ministry of Agriculture and Farmers Welfare, Directorate of Marketing and Inspection, *Current daily price of various commodities from various markets (Mandi)* via AGMARKNET / Open Government Data Platform India (https://data.gov.in/catalog/current-daily-price-various-commodities-various-markets-mandi) supplies modal prices per quintal (`Modal_Price / 100` for price/kg when unit is quintal) under strict `(Commodity, Market, Date)` matching.
   - NASA *POWER Daily API* (https://power.larc.nasa.gov/docs/services/api/temporal/daily/) provides gridded meteorological data distinct from inside-truck cargo sensors.

3. **Post-Harvest Temperature & Shelf-Life Modeling (Kitinoja & Kader; Kader, 2002; IFST, 2018; Jedermann et al., 2014a, 2014b):**
   - Kitinoja & Kader (*Small-Scale Postharvest Handling Practices*, UC Davis / FAO, https://www.fao.org/4/ae075e/ae075e21.htm), FAO Chapter 2 (*Basic harvest and post-harvest handling considerations*, https://www.fao.org/4/y4358E/y4358e05.htm), and Kader (2002, *Postharvest Technology of Horticultural Crops*, 3rd ed., UC ANR Pub 3311, `ISBN 978-1-879906-51-8`, https://postharvest.ucdavis.edu/ar/node/5523) establish that safe temperatures and chilling thresholds depend heavily on commodity, cultivar, and maturity.
   - Institute of Food Science & Technology (2018), *"Modelling temperature dependence of reactions in foods"*, *Food Science and Technology*, 32(1), 38 (https://academic.oup.com/fst/article/32/1/38/7818609), explains the empirical `Q10` temperature-acceleration approximation over limited ranges—directly supporting our configurable `is_placeholder=true` flagging for unvalidated cultivar `Q10` and reference shelf-life hours.
   - Jedermann, Nicometo, Uysal, & Lang (2014a), *"Reducing food losses by intelligent food logistics"*, *Phil. Trans. R. Soc. A*, 372:20130302 (https://doi.org/10.1098/rsta.2013.0302), and Jedermann, Praeger, Geyer, & Lang (2014b), *"Remote quality monitoring in the banana chain"*, *Phil. Trans. R. Soc. A*, 372:20130303 (https://doi.org/10.1098/rsta.2013.0303), motivate shelf-life tracking, FEFO visibility, and sensor-driven warnings.

4. **Machine Learning in Food Chains & Distributed Algorithms (Eze et al., 2024; Olawale et al., 2025; Opara et al., 2024; Meng et al., 2016; Rousseeuw, 1987; Han et al., 2000):**
   - Eze et al. (2024), *"Machine learning-based optimal temperature management model for safety and quality control of perishable food supply chain"*, *Scientific Reports*, 14, 27228 (https://doi.org/10.1038/s41598-024-70638-6), applies K-Means to group perishable temperature requirements (without route-level loss profiling).
   - Olawale, Olawumi, & Oladapo (2025), *"Sustainable farming with machine learning solutions for minimizing food waste"*, *Journal of Stored Products Research*, 112, 102611 (https://doi.org/10.1016/j.jspr.2025.102611), surveys ML across supply stages including transport.
   - Opara, Opara, Okolie, & Fawole (2024), *"Machine learning application in horticulture and prospects for predicting fresh produce losses and waste: A review"*, *Plants*, 13(9), 1200 (https://doi.org/10.3390/plants13091200), highlights the scarcity of physically measured field loss records and data quality gaps.
   - Han, Pei, & Yin (2000), *"Mining frequent patterns without candidate generation"*, *Proc. ACM SIGMOD*, pp. 1–12 (https://doi.org/10.1145/342009.335372), introduces the FP-tree / FP-Growth algorithm.
   - Meng et al. (2016), *"MLlib: Machine learning in Apache Spark"*, *JMLR*, 17(34), 1–7 (https://jmlr.org/papers/v17/15-237.html), and Apache Software Foundation (2024), *Apache Spark 3.5.7 MLlib Guide* (https://spark.apache.org/docs/3.5.7/ml-guide.html), anchor our distributed Spark MLlib pipelines, while Rousseeuw (1987), *J. Comput. Appl. Math.*, 20, 53–65 (https://doi.org/10.1016/0377-0427(87)90125-7), defines Silhouette cluster validation.

**Research Gap (within these surveyed sources):** Across the surveyed references, individual studies address temperature-tier K-Means clustering, cold-chain sensing, market prices, or MLlib algorithms separately, whereas **none of these surveyed sources** integrates route-level Spark MLlib K-Means profiling, `loss=high` FP-Growth pattern mining, post-harvest Degree-Hours/`Q10` shelf life, non-probabilistic Data Confidence deductions, and explainable simulation in one provenance-guarded pipeline.

---

## 5. Methodology

The modular offline pipeline (`src/run_all.py`) executes Phases 2–9 sequentially and writes Parquet datasets, saved MLlib models, JSON summaries, and fast CSV aggregates for Streamlit:

1. **Ingestion & Strict Joins (`src/data_ingestion.py`, `src/synthetic_generator.py`):** Explicit PySpark `StructType` schemas load `fao_food_loss_database.csv` (from `d:\BDA\DATA SET\Data (1).csv`), user uploads (`data/raw/uploads/`), Agmarknet CSVs, sensor logs, and fallback synthetic records (`seed=42`, `10,000` trips across `150` routes and `24` months, plus `30,000` sensor rows). Missing join keys remain `null`.
2. **Quality Gate & Non-Destructive Anomalies (`src/quality_gate.py`, `src/anomaly_detector.py`):** Validates nulls, duplicate `Trip_ID`, impossible temperatures (`< -15 C` or `> 60 C`), negative/zero distance, invalid units, and invalid quantities, moving failures to `data/quarantine/`. On clean trips, `IQR * 1.5` and `|Z| > 3.0` flag temperature spikes, duration extremes, odd quantities/losses, and sensor mismatches (`Is_Anomaly = true`), keeping `rows_deleted = 0`.
3. **Thermal & Economic Features (`src/feature_engineering.py`, `config/commodities_config.json`):** Computes Degree-Hours (using sensor segments when available, else trip temperature and duration), `Q10` Shelf-Life Used % above chilling limits, `Lost_KG`, `Lost_Value_INR` (`Modal_Price / 100`), non-leaky `Earlier_Avg_Loss_Pct` (preceding trips only on `(Route_ID, Commodity)`), and `900` route-commodity feature rows.
4. **Spark MLlib K-Means (`src/kmeans_clustering.py`):** `StringIndexer -> OneHotEncoder -> VectorAssembler -> StandardScaler -> KMeans` trained on `900` route-commodity rows across `k = 2..10`, strictly excluding Risk Score. Clusters are named from feature averages and tested over 5 seeds (`42, 7, 101, 202, 999`).
5. **Spark MLlib FP-Growth & ALS Eligibility (`src/fpgrowth_mining.py`):** Discretizes trips into labeled items (`commodity=`, `temp=`, `duration=`, `storage=`, `season=`, `distance=`, `loss=`), runs FP-Growth (`minSupport=0.04, minConfidence=0.35`), retains rules with `consequent=['loss=high']` and `lift > 1.0`, and explicitly skips ALS when no real `operator_action_history.csv` exists.
6. **Risk Score & Data Confidence (`src/risk_and_confidence.py`, `config/risk_config.json`):** Computes:
   $$R = 100 \times (0.30\,s_T + 0.20\,s_D + 0.10\,s_K + 0.10\,s_C + 0.20\,s_H + 0.10\,s_S)$$
   banded into Low (`< 30`), Medium (`30 to < 55`), High (`55 to < 75`), and Critical (`75+`). Confidence starts at `100` and subtracts fixed deductions for missing fields, `Synthetic` provenance, missing sensor log, `< 5` earlier route trips, and quality/anomaly flags.
7. **Alerts, Recommendations & Analytics (`src/recommendations_and_alerts.py`, `src/analytics_and_simulation.py`):** Generates `Real-Time (Actual Sensor)` vs. `Demonstration (Synthetic/Historical)` alerts, `900` structured recommendations (`Problem`, `Features`, `Pattern`, `Reason`, `Expected_Improvement`), What-If simulation, greedy Index-per-Rupee budget ranking, observational CSV intervention tracking, `±20%` weight sensitivity, and 90-day trend comparison.
8. **14-Page Dashboard (`dashboard/app.py`):** Streamlit reads saved CSV/JSON files only with `@st.cache_data`, keeping Spark offline.

---

## 6. Observed Results (Verified Pipeline Execution)

All numbers below were directly measured from executing `tests\test_end_to_end.py` (`103.52s` total runtime across Phases 2–9):

### 6.1 Data Quality, Provenance & Anomalies
- **Total trips processed:** `10,000` (`100%` Synthetic fallback, `Actual : Synthetic ratio = 0.0`), `30,000` sensor rows, `12` FAO reference summary rows.
- **Quality gate:** `10,000` clean rows (`100.0%` pass rate), `0` quarantined rows.
- **Anomalies flagged (0 deleted):** `589` total (`523` temp spikes, `32` long durations, `37` odd losses, `0` odd quantities, `0` sensor inconsistencies).

### 6.2 Commodity, Seasonal & Economic Summary
- **Overall averages & totals (`10,000` trips):** Avg Degree-Hours = `155.07 C·h`, Avg Shelf-Life Used = `7.205%`, Total Lost Produce = `14,675,198.69 kg`, Total Estimated Value Lost = `Rs. 372,700,812.43` (synthetic baseline modal price / 100).
- **By Season (`Avg_Loss_Pct` | `Avg_Risk_Score` | `Avg_Temp_C`):**
  - **Summer** (`2,505` trips): `21.06%` | Risk `62.15` | `25.58 C`
  - **Monsoon** (`3,355` trips): `19.33%` | Risk `62.92` | `23.91 C`
  - **Post-monsoon** (`2,498` trips): `17.99%` | Risk `62.71` | `22.37 C`
  - **Winter** (`1,642` trips): `16.21%` | Risk `55.55` | `20.49 C`
- **By Commodity (`Avg_Loss_Pct` | `Avg_Risk_Score` | `Avg_Shelf_Life_Used_Pct`):**
  - **Tomato** (`2,176` trips): `24.96%` | Risk `67.37` | `8.37%`
  - **Banana** (`1,591` trips): `22.10%` | Risk `63.85` | `8.61%`
  - **Mango** (`1,394` trips): `21.94%` | Risk `64.97` | `9.89%`
  - **Onion** (`1,702` trips): `17.67%` | Risk `58.76` | `2.97%`
  - **Other** (`1,419` trips): `13.89%` | Risk `58.08` | `9.49%`
  - **Potato** (`1,718` trips): `11.26%` | Risk `54.41` | `4.56%`

### 6.3 Spark MLlib K-Means (`k = 2..10`) & Seed Stability
- **Chosen `k`:** `6` (Silhouette = `0.3928`, WSSSE = `7236.2646`), selected at the local Silhouette peak in `k = 3..7` and WSSSE elbow before Silhouette drops at `k = 7` (`0.3681`).
- **Cluster Profiles (`900` route-commodity pairs):**
  - **C2 (High-Loss, Tomato / Lower-Thermal-Stress / Short-Haul):** `124` pairs, `1,797` trips, `25.72%` avg loss.
  - **C5 (High-Loss, Mango / Thermal-Exposed / Long-Haul / Low-Reefer):** `181` pairs, `1,823` trips, `23.68%` avg loss.
  - **C3 (Moderate-Loss, Onion / Thermal-Exposed / Short-Haul):** `147` pairs, `1,677` trips, `17.78%` avg loss.
  - **C0 (Moderate-Loss, Banana / Lower-Thermal-Stress / Short-Haul):** `216` pairs, `2,243` trips, `16.77%` avg loss.
  - **C4 (Moderate-Loss, Other / Lower-Thermal-Stress / Long-Haul / Low-Reefer):** `115` pairs, `1,103` trips, `14.32%` avg loss.
  - **C1 (Low-Loss, Potato / Thermal-Exposed / Long-Haul / Low-Reefer):** `117` pairs, `1,357` trips, `11.68%` avg loss.
- **Multi-seed stability (`k=6`):** Silhouette ranged cleanly from `0.3638` (`seed=999`) to `0.4073` (`seed=101`), with `0.3928` (`42`), `0.3923` (`7`), and `0.4021` (`202`).

### 6.4 Spark MLlib FP-Growth & ALS Status
- **Frequent itemsets:** `548`; total raw rules: `859`; **Filtered high-loss rules (`consequent=['loss=high']` and `lift > 1.0`):** `119`.
- **Top rule observed:** `commodity=tomato + storage=open + temp=high -> loss=high` (`support = 0.0512`, `confidence = 0.9961`, `lift = 2.2205`). *(Provenance warning displayed: synthetic patterns partly reflect generator rules.)*
- **ALS status:** `als_executed = false` because no real `operator_action_history.csv` exists.

### 6.5 Risk Score, Confidence, Sensitivity, Alerts & Monitoring
- **Specification Unit Tests:** Tomato, `25 C`, `10 h`, `400 km`, `open`, `15%` history = `72.3` (`High`); at `13 C`, `6 h`, `insulated` = `33.0` (`Medium`). Both pass exact assertion checks.
- **Trip Risk Distribution (`avg = 61.46`):** Low `736`, Medium `2,241`, High `4,709`, Critical `2,314`.
- **Route Risk Distribution (`150` routes):** Medium `37`, High `110`, Critical `3`.
- **Data Confidence (`avg = 57.99 / 100`):** Medium `9,736`, Low `264` (capped primarily due to `Synthetic` deductions).
- **±20% Weight Sensitivity (`12` runs):** Max mean absolute risk shift = `4.603` points; max band-change percentage = `21.78%`.
- **Alerts (`Demonstration (Synthetic/Historical)` = `10,000`, `Real-Time` = `0`):** `9,765` trips had `>= 1` alert (`8,890` temperature limit, `7,184` over planned duration, `3,620` high-loss cluster).
- **Recommendations & Default Budget (`Rs. 1,000,000`):** `900` explainable recommendations (`760` Cold Chain Storage Upgrade, `139` Pre-Cooling & Temp Control, `1` Dispatch & Transit Time Control; average simulated risk reduction `27.74` points); greedy Index-per-Rupee selects `7` interventions allocating `Rs. 970,000` (`Rs. 30,000` remaining).
- **90-Day Route Monitoring (`150` routes):** `76 Stable`, `41 Improving`, `33 Worsening` (`>= +5` risk points).

---

## 7. Limitations

1. **Synthetic Trip Baseline:** Until `Actual` CSVs, real `Agmarknet` daily mandi CSVs, and real truck sensor logs are uploaded, mined loss values and FP-Growth rules partly reflect the synthetic generator's distributions (`Actual : Synthetic = 0.0`).
2. **Unvalidated Shelf-Life Constants:** `Q10` and `ref_shelf_life_hours` values in `config/commodities_config.json` are marked `is_placeholder=true` pending cultivar-specific laboratory verification.
3. **No Alternative-Route Telemetry:** Without GPS/traffic telemetry for competing physical highways, recommendations address handling conditions on each corridor and never claim a route is physically optimal.
4. **Observational Intervention Comparison:** Before/after CSV intervention logs compare matching route/commodity/season windows without randomized controls and therefore claim **no causation**.
5. **Non-Probabilistic Scores:** Both `Risk_Score` (`0–100`) and `Data_Confidence` (`0–100`) are transparent rubric scores, not calibrated statistical loss probabilities.

---

## 8. Future Scope

1. **Direct Real Data Integration:** Connect scheduled exports from state mandi APIs (`Agmarknet`), IoT cold-chain loggers, and shipper ERP CSVs into `data/raw/uploads/` so `Actual` records replace synthetic fallback data.
2. **Cultivar-Specific Post-Harvest Calibration:** Replace `is_placeholder=true` `Q10` and shelf-life parameters with validated Indian horticultural variety constants.
3. **ALS Collaborative Filtering Activation:** Once operators log verified action ratings and outcomes into `data/interventions/operator_action_history.csv`, activate Spark MLlib ALS to rank operator-preferred interventions.
4. **Multi-Corridor Routing Telemetry:** Ingest alternative route travel times and road-quality feeds to enable true physical route comparison.
5. **Live Streaming Alerts:** Upgrade batch sensor log ingestion to Spark Structured Streaming (reading real IoT telemetry) while retaining the same strict `Real-Time` vs. `Demonstration` guardrails.
