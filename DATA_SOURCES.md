# Data Sources, Download Steps, and Provenance Rules

This project strictly separates **Actual**, **Derived**, **Synthetic**, and **Simulated** records.

---

## 1. FAO Food Loss and Waste Database (`data/raw/fao_food_loss_database.csv`)
- **Official Source:** https://www.fao.org/platform-food-loss-waste/flw-data/en/
- **How to Download (Step-by-Step):**
  1. Open the FAO FLW Database link above.
  2. Filter **Commodity** (e.g., Tomatoes, Mangoes, Bananas, Onions, Potatoes) and optionally **Country** (e.g., India) and **Supply Chain Stage** (Transport, Storage, Wholesale).
  3. Click **Export / Download CSV** and save the file as `data/raw/fao_food_loss_database.csv`.
- **Included Reference File:** Your provided `Data (1).csv` (33,800 FAO records) is copied to `data/raw/fao_food_loss_database.csv`.
- **Strict Rule:** FAO values are **reference ranges only** (min, median, max across studies). They are **never** assigned as measured trip loss for an individual truck trip.

---

## 2. Agmarknet / Open Government Data India — Daily Mandi Prices (`data/raw/agmarknet/`)
- **Official Sources:**
  - https://agmarknet.gov.in/home
  - https://data.gov.in/catalog/current-daily-price-various-commodities-various-markets-mandi
- **How to Download (Step-by-Step):**
  1. Visit `data.gov.in` (above) or `agmarknet.gov.in` -> Price & Arrival Reports -> Marketwise Daily Report.
  2. Select State, Market (Mandi), Commodity (`Tomato`, `Mango`, `Banana`, `Onion`, `Potato`), and Date range.
  3. Export as CSV (matching `data/sample/agmarknet_upload_template.csv` with columns `Commodity,Market,Date,Modal_Price,Price_Unit,Price_Source`) and place inside `data/raw/agmarknet/`.
- **Strict Join Rule:** Join **only** on exact `(Commodity, Market, Date)` where `Market` matches `Destination` (case-insensitive). Never force a join on commodity alone. Unmatched trips remain empty (`null`).
- **Price Conversion:** Only when price unit is per quintal (100 kg), compute `Price_Per_KG = Modal_Price / 100.0`.

---

## 3. Trip Records & User CSV Uploads (`data/raw/uploads/`)
- **Template:** `data/sample/actual_trip_upload_template.csv`
- **Required Columns:**
  `Trip_ID, Route_ID, Source, Destination, Commodity, Distance_KM, Temperature, Duration_Hours, Planned_Duration_Hours, Storage_Type, Arrival_Quantity, Quantity_Unit, Modal_Price, Food_Loss_Percentage, Date, Season, Record_Type, Loss_Source`
- **How to Upload:** Place real trip CSV files inside `data/raw/uploads/` (or upload via the Streamlit Dashboard in Phase 10). Real observations must be labelled `Record_Type = Actual` (or `Derived` if computed from verified sub-records) with `Loss_Source` stating the measurement source.

---

## 4. Sensor Logs (`data/raw/sensors/` & `data/raw/synthetic_sensor_logs_30000.csv`)
- **Strict Join Rule:** Join sensor logs on `Trip_ID`, or `(Facility_ID, Time_Window)` when `Timestamp` falls inside `[Trip Date 00:00, Trip Date + Duration_Hours]`. Never force a join; trips without matching sensors retain empty sensor fields (`Has_Sensor_Log = False`).

---

## 5. Synthetic Trip & Sensor Fallback Data (Seed `42`)
- **Files:** `data/raw/synthetic_trip_records_10000.csv` (10,000 trips, 150 routes, `2024-01-01` to `2025-12-31`) and `data/raw/synthetic_sensor_logs_30000.csv` (30,000 sensor rows).
- **Important Notes:**
  - Every generated row is permanently labelled `Record_Type = Synthetic` and `Loss_Source = "Synthetic generator; not measured trip loss"`.
  - In synthetic rows, `Arrival_Quantity` represents the trip load (kg).
  - Patterns mined from synthetic data partly reflect the synthetic generator rules and are never reported as real-world discoveries.
