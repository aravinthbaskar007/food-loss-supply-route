# Viva & Project Demonstration Script

**Project Title:** Pattern Mining and Profiling of Supply Routes by Food-Loss Profile with Spark MLlib  
**Estimated Demo Time:** 8–10 Minutes

---

## Step 1: Pre-Demo Command Check (Windows PowerShell)

1. Verify the end-to-end pipeline and all saved tests pass:
```powershell
Set-Location C:\Users\DELL\.gemini\antigravity\scratch\food-loss-supply-route
.\.venv\Scripts\python.exe tests\test_end_to_end.py
```
2. Launch the 14-page Streamlit dashboard (opens cleanly using saved CSV/JSON outputs without rerunning Spark):
```powershell
Set-Location C:\Users\DELL\.gemini\antigravity\scratch\food-loss-supply-route
.\.venv\Scripts\python.exe -m streamlit run dashboard\app.py
```
Open `http://localhost:8501` in your browser.

---

## Step 2: Live Walkthrough Sequence (Pages 1–14)

1. **Page 1 — Overview (1 min):**
   - Point out the top KPIs: `10,000` clean trips, `18.92%` avg loss, `113 / 150` High & Critical routes, `14,675,199 kg` lost produce, `Rs. 372,700,812` estimated economic exposure, and `Actual : Synthetic = 0 : 10,000 (0.0)`.
   - Explain why the provenance banner explicitly states these are `Synthetic` demonstration records.

2. **Page 2 & Page 3 — Quality Gate & Commodity Profiles (1 min):**
   - On **Page 2**, show the Quality Gate (`100%` pass rate, `0` quarantined) and demonstrate the CSV template download + schema-validated upload box.
   - On **Page 3**, highlight separate rules for cold-stored onion (`0–2 C`) vs. ambient onion (`25–30 C`), `is_placeholder=true` flags on `Q10` / shelf-life hours, and FAO reference ranges labeled as context only.

3. **Page 5 — Spark MLlib K-Means & FP-Growth (1.5 min):**
   - Show Elbow (WSSSE) & Silhouette curves (`k=2..10`), explaining why `k=6` (`Silhouette=0.3928`) was chosen and confirming **Risk Score was excluded from K-Means inputs**.
   - Show the 6 named clusters (`C2` Tomato High-Loss `25.72%`, `C5` Mango High-Loss `23.68%`, down to `C1` Potato Low-Loss `11.68%`).
   - Scroll to the `119` FP-Growth rules (`consequent=loss=high`, `lift > 1.0`, top rule `lift = 2.2205`) and highlight the generator warning and ALS skip explanation.

4. **Page 6 & Page 7 — Explainable Recommendations & What-If Simulator (2 min):**
   - On **Page 6**, expand one High-Risk corridor card to read all 5 required fields: **Problem**, **Features**, **Pattern (FP-Growth)**, **Reason**, and **Expected Improvement (Simulated)**, noting zero claims of "route-optimal".
   - On **Page 7**, enter the specification benchmark: `tomato`, `25 C`, `10 h`, `400 km`, `open`, `15%` history (`72.33 High`) vs. `13 C`, `6 h`, `insulated` (`33.00 Medium`), and point out the `SIMULATED COMPARISON` disclaimer (never food saved).

5. **Page 9, Page 10 & Page 11 — Alerts, Shelf Life & Priority Budget (1.5 min):**
   - On **Page 9**, distinguish `Demonstration (Synthetic/Historical)` alerts from `Real-Time` alerts and show `589` flagged IQR/Z-score anomalies (`0` rows deleted).
   - On **Page 10**, explain Degree-Hours (`155.07 C·h` avg) and `Q10` Shelf-Life Used (`7.21%` avg).
   - On **Page 11**, edit an intervention cost or budget (`Rs. 1,000,000`), watch the greedy **Index per Rupee** selector re-rank the top 7 routes (`Rs. 970,000` allocated), and note the non-saving disclaimer.

6. **Page 12, Page 13 & Page 14 — Interventions, One-Route Intelligence & Model Trust (1.5 min):**
   - On **Page 12**, show the CSV Intervention Tracker form (observational, no causation claimed) and the 90-day monitoring summary (`76 Stable`, `41 Improving`, `33 Worsening`).
   - On **Page 13**, select a single `Route_ID` (e.g., `R001` or `R141`) to inspect all route telemetry, clusters, patterns, recommendations, and economic loss in one view.
   - On **Page 14**, show Data Confidence deductions (`avg = 57.99 / 100`), `±20%` weight sensitivity (`max mean shift = 4.603 pts`), and 5-seed K-Means stability.

---

## Step 3: Anticipated Viva Questions & Answers

- **Q1: Why didn't you run ALS collaborative filtering?**  
  *A:* ALS requires real historical operator action ratings or outcomes. Running ALS on synthetic trips without real operator choices would fabricate preferences, so the pipeline logs `als_executed = false` and explains why.
- **Q2: Why is Risk Score excluded from K-Means features?**  
  *A:* Including Risk Score in clustering inputs would cause circular leakage—grouping routes by the same score we later evaluate clusters against. Clusters are formed purely from physical/operational features and loss outcomes.
- **Q3: Does a risk reduction of 39.3 points in What-If save 39.3% food?**  
  *A:* No. Risk Score (`0–100`) is a weighted exposure rubric, not a biological spoilage predictor; we explicitly label What-If reductions as simulated score changes and show historical existing losses separately.
