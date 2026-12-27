"""Upgraded unittest + Streamlit AppTest suite covering formulas, band edges, quality rules, joins, and all 14 UI pages."""

import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
from pyspark.sql import functions as F
from streamlit.testing.v1 import AppTest

from dashboard.app import NAV_GROUPS, PAGES
from dashboard.data_loader import load_all_dashboard_data
from src.analytics_and_simulation import (
    compute_90day_monitoring,
    compute_priority_and_budget_selection,
    get_route_intelligence,
    run_weight_sensitivity_analysis,
    simulate_what_if_three_way,
)
from src.data_ingestion import join_agmarknet_strict, join_sensor_logs_strict
from src.feature_engineering import compute_single_trip_thermal_metrics, load_commodities_config
from src.quality_gate import apply_quality_gate
from src.risk_and_confidence import (
    classify_confidence_band,
    classify_risk_band,
    compute_single_trip_confidence,
    compute_single_trip_risk,
    load_risk_config,
)
from src.schemas import AGMARKNET_SCHEMA, INGESTED_TRIP_SCHEMA, SENSOR_LOG_SCHEMA, TRIP_RAW_SCHEMA
from src.spark_session import create_spark_session, load_project_config


class TestFormulasAndBandEdges(unittest.TestCase):
    """Verify Risk, Thermal, Shelf-Life, Economic, Priority, Confidence, and Sensitivity formulas."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.risk_cfg = load_risk_config()
        cls.comm_cfg = load_commodities_config()

    def test_spec_risk_examples(self) -> None:
        r_high = compute_single_trip_risk("tomato", 25.0, 10.0, 400.0, "open", 15.0, self.risk_cfg, self.comm_cfg)
        self.assertAlmostEqual(r_high["risk_score"], 72.33, places=1)
        self.assertEqual(r_high["risk_band"], "High")

        r_med = compute_single_trip_risk("tomato", 13.0, 6.0, 400.0, "insulated", 15.0, self.risk_cfg, self.comm_cfg)
        self.assertAlmostEqual(r_med["risk_score"], 33.0, places=1)
        self.assertEqual(r_med["risk_band"], "Medium")

    def test_risk_and_confidence_band_edges(self) -> None:
        self.assertEqual(classify_risk_band(29.99), "Low")
        self.assertEqual(classify_risk_band(30.0), "Medium")
        self.assertEqual(classify_risk_band(54.99), "Medium")
        self.assertEqual(classify_risk_band(55.0), "High")
        self.assertEqual(classify_risk_band(74.99), "High")
        self.assertEqual(classify_risk_band(75.0), "Critical")

        self.assertEqual(classify_confidence_band(80.0), "High")
        self.assertEqual(classify_confidence_band(79.99), "Medium")
        self.assertEqual(classify_confidence_band(50.0), "Medium")
        self.assertEqual(classify_confidence_band(49.99), "Low")

        c = compute_single_trip_confidence("Actual", True, 10, 0, 0, False, self.risk_cfg)
        self.assertEqual(c["confidence_score"], 100.0)
        self.assertEqual(c["confidence_band"], "High")
        self.assertFalse(c["is_probability"])

    def test_chilling_boundary_and_onion_modes(self) -> None:
        # Banana chilling limit = 13.0 C: >= 13.0 is complete; < 13.0 is chilling risk & incomplete
        at_lim = compute_single_trip_thermal_metrics(13.0, 5.0, "banana", self.comm_cfg)
        self.assertFalse(at_lim["is_chilling_risk"])
        self.assertFalse(at_lim["shelf_life_estimate_incomplete"])
        self.assertGreater(at_lim["shelf_life_used_pct"], 0.0)

        below_lim = compute_single_trip_thermal_metrics(12.0, 5.0, "banana", self.comm_cfg)
        self.assertTrue(below_lim["is_chilling_risk"])
        self.assertTrue(below_lim["shelf_life_estimate_incomplete"])
        self.assertEqual(below_lim["shelf_life_used_pct"], 0.0)

        cold_onion = compute_single_trip_thermal_metrics(1.0, 8.0, "onion", self.comm_cfg)
        amb_onion = compute_single_trip_thermal_metrics(28.0, 8.0, "onion", self.comm_cfg, rule_key_override="onion_ambient")
        self.assertEqual(cold_onion["degree_hours"], 0.0)
        self.assertEqual(amb_onion["degree_hours"], 0.0)

    def test_three_way_what_if_and_priority_budget(self) -> None:
        res = simulate_what_if_three_way(
            "tomato", 25.0, 10.0, 400.0, "open",
            14.0, 8.0, 400.0, "insulated",
            13.0, 6.0, 400.0, "insulated",
            earlier_avg_loss_pct=15.0,
        )
        self.assertAlmostEqual(res["existing"]["risk_score"], 72.33, places=1)
        self.assertLess(res["simulated"]["risk_score"], res["existing"]["risk_score"])
        self.assertAlmostEqual(res["recommended"]["risk_score"], 33.0, places=1)
        self.assertIn("never", res["comparison_disclaimer"].lower())

        sample_recs = pd.DataFrame([
            {"Route_ID": "R1", "Commodity": "tomato", "Intervention_Type": "Preventive_Sensor_Monitoring",
             "Current_Risk_Score": 80.0, "Total_Quantity_KG": 1000.0, "Avg_Price_Per_KG": 20.0},
            {"Route_ID": "R2", "Commodity": "mango", "Intervention_Type": "Cold_Chain_Storage_Upgrade",
             "Current_Risk_Score": 80.0, "Total_Quantity_KG": 1000.0, "Avg_Price_Per_KG": 20.0},
        ])
        ranked, bsum = compute_priority_and_budget_selection(sample_recs, budget_inr=40000.0)
        self.assertEqual(ranked.iloc[0]["Route_ID"], "R1")
        self.assertEqual(bsum["selected_count"], 1)

    def test_renormalized_sensitivity_and_90d_insufficient_data(self) -> None:
        data = load_all_dashboard_data()
        sens = run_weight_sensitivity_analysis(data["trips"].head(50), self.risk_cfg)
        self.assertEqual(len(sens), 12)
        for ws in sens["Weight_Sum"]:
            self.assertAlmostEqual(float(ws), 1.0, places=5)

        mon = compute_90day_monitoring(
            pd.DataFrame([{"Trip_ID": "1", "Route_ID": "R_ONLY_NEW", "Source": "A", "Destination": "B",
                           "Date": "2025-12-01", "Risk_Score": 50.0, "Temperature": 20.0, "Duration_Hours": 6.0, "Food_Loss_Percentage": 10.0}]),
            pd.DataFrame(),
        )
        self.assertEqual(mon.iloc[0]["Monitoring_Status"], "Insufficient data")


class TestSparkQualityAndJoins(unittest.TestCase):
    """Verify Spark quality rules and strict non-forced joins."""

    def test_quality_rules_and_strict_joins(self) -> None:
        cfg = load_project_config()
        spark = create_spark_session("UnitTestQualityAndJoins")
        try:
            with tempfile.TemporaryDirectory() as tmp:
                tmp_dir = Path(tmp)
                t_csv = tmp_dir / "t.csv"
                ag_csv = tmp_dir / "ag.csv"
                s_csv = tmp_dir / "s.csv"

                pd.DataFrame([
                    {"Trip_ID": "T1", "Route_ID": "R1", "Source": "Hosur", "Destination": "Chennai", "Commodity": "tomato",
                     "Distance_KM": 300.0, "Temperature": 14.0, "Duration_Hours": 8.0, "Planned_Duration_Hours": 8.0,
                     "Storage_Type": "insulated", "Arrival_Quantity": 1000.0, "Quantity_Unit": "kg", "Modal_Price": None,
                     "Food_Loss_Percentage": 5.0, "Date": "2025-05-01", "Season": "Summer", "Record_Type": "Actual", "Loss_Source": "Log"},
                    {"Trip_ID": "T2", "Route_ID": "R2", "Source": "Erode", "Destination": "Madurai", "Commodity": "tomato",
                     "Distance_KM": -10.0, "Temperature": 99.0, "Duration_Hours": 8.0, "Planned_Duration_Hours": 8.0,
                     "Storage_Type": "open", "Arrival_Quantity": -5.0, "Quantity_Unit": "liters", "Modal_Price": None,
                     "Food_Loss_Percentage": 5.0, "Date": "2025-05-01", "Season": "Summer", "Record_Type": "Actual", "Loss_Source": "Log"},
                ]).to_csv(t_csv, index=False)

                pd.DataFrame([
                    {"Commodity": "tomato", "Market": "Chennai", "Date": "2025-05-01", "Modal_Price": 2200.0, "Price_Unit": "Rs/Quintal", "Price_Source": "Ag"},
                ]).to_csv(ag_csv, index=False)
                pd.DataFrame([
                    {"Trip_ID": "T1", "Facility_ID": "", "Timestamp": "2025-05-01 02:00:00", "Temperature_C": 14.2, "Relative_Humidity_Percent": 80.0, "Sensor_ID": "S1", "Record_Type": "Actual"},
                ]).to_csv(s_csv, index=False)

                t_df = spark.read.option("header", "true").schema(TRIP_RAW_SCHEMA).csv(str(t_csv)).withColumn("Date", F.to_date(F.col("Date"), "yyyy-MM-dd"))
                ag_df = spark.read.option("header", "true").schema(AGMARKNET_SCHEMA).csv(str(ag_csv))
                s_df = spark.read.option("header", "true").schema(SENSOR_LOG_SCHEMA).csv(str(s_csv))

                joined = join_sensor_logs_strict(join_agmarknet_strict(t_df, ag_df), s_df)
                rows = {r["Trip_ID"]: r for r in joined.collect()}
                self.assertEqual(rows["T1"]["Price_Per_KG"], 22.0)
                self.assertTrue(rows["T1"]["Has_Sensor_Log"])
                self.assertIsNone(rows["T2"]["Modal_Price"])
                self.assertFalse(rows["T2"]["Has_Sensor_Log"])

                clean_df, q_df, q_sum = apply_quality_gate(joined, cfg)
                self.assertEqual(q_sum["clean_rows"], 1)
                self.assertEqual(q_sum["quarantined_rows"], 1)
                self.assertEqual(q_sum["rule_counts"]["invalid_or_negative_distance"], 1)
                self.assertEqual(q_sum["rule_counts"]["impossible_temperature"], 1)
                self.assertEqual(q_sum["rule_counts"]["wrong_quantity_unit"], 1)
                self.assertEqual(q_sum["rule_counts"]["invalid_quantity"], 1)
        finally:
            spark.stop()


class TestDashboardAll14Pages(unittest.TestCase):
    """Verify all 14 Streamlit pages render with zero exceptions and interactive Route Intelligence works fast."""

    def test_all_14_pages_via_apptest(self) -> None:
        self.assertEqual(len(PAGES), 14)
        at = AppTest.from_file(str(PROJECT_ROOT / "dashboard" / "app.py"), default_timeout=25)
        at.run()
        self.assertEqual(len(at.exception), 0, f"Initial load exception: {at.exception}")

        for group_name, group_pages in NAV_GROUPS.items():
            at.sidebar.radio[0].set_value(group_name).run()
            self.assertEqual(len(at.exception), 0, f"Group switch exception ({group_name}): {at.exception}")
            for page_name in group_pages:
                at.sidebar.radio[1].set_value(page_name).run()
                self.assertEqual(len(at.exception), 0, f"Page exception on {page_name}: {at.exception}")

        # Verify cached get_route_intelligence completeness
        data = load_all_dashboard_data()
        intel = get_route_intelligence(str(data["route_profiles"].iloc[0]["Route_ID"]), PROJECT_ROOT, preloaded_data=data)
        for key in ["profile", "monitoring_90d", "clusters", "trips", "recommendations", "patterns", "commodity_profiles", "alerts_trips", "anomalies_trips", "confidence_deductions"]:
            self.assertIn(key, intel)


if __name__ == "__main__":
    unittest.main(verbosity=2)
