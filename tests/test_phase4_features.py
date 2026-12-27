"""Phase 4 tests: Degree-Hours (E2), Q10 Shelf-Life Used (E3), Lost KG/Value (E4), non-leaky history, and full run."""

import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
from pyspark.sql import functions as F

from src.feature_engineering import (
    compute_single_trip_thermal_metrics,
    compute_trip_features,
    load_commodities_config,
)
from src.run_phase4 import run_phase4
from src.schemas import INGESTED_TRIP_SCHEMA, SENSOR_LOG_SCHEMA
from src.spark_session import create_spark_session
from src.windows_hadoop import get_project_root


def test_thermal_formulas_and_commodity_rules() -> None:
    """Verify E2 Degree-Hours, E3 Q10 Shelf-Life Used, and separate onion/other rules."""
    comm_cfg = load_commodities_config()

    # Tomato: range 12.5-15.0 C, Q10=2.0, Tref=13.5, ref_hours=336
    # At 25 C for 10 h -> deg_outside = 10, degree_hours = 100
    # shelf_life_used = 10 * 2^((25-13.5)/10) / 336
    m = compute_single_trip_thermal_metrics(25.0, 10.0, "tomato", comm_cfg)
    assert abs(m["degree_hours"] - 100.0) < 1e-6
    expected_frac = (10.0 * (2.0 ** ((25.0 - 13.5) / 10.0))) / 336.0
    assert abs(m["shelf_life_used_fraction"] - expected_frac) < 1e-5

    # Below chilling limit (banana chilling=13.0, T=10.0, 5 h): deg_out=3 -> 15 degree-hours, incomplete estimate
    m_chill = compute_single_trip_thermal_metrics(10.0, 5.0, "banana", comm_cfg)
    assert abs(m_chill["degree_hours"] - 15.0) < 1e-6
    assert m_chill["shelf_life_used_fraction"] == 0.0
    assert m_chill["chilling_exposure_hours"] == 5.0
    assert m_chill["is_chilling_risk"] is True
    assert m_chill["shelf_life_estimate_incomplete"] is True

    # Exact chilling boundary (banana chilling=13.0, T=13.0, 5 h): at or above limit -> complete, not chilling risk
    m_at_chill = compute_single_trip_thermal_metrics(13.0, 5.0, "banana", comm_cfg)
    assert m_at_chill["is_chilling_risk"] is False
    assert m_at_chill["shelf_life_estimate_incomplete"] is False
    assert m_at_chill["shelf_life_used_fraction"] > 0.0
    assert m_at_chill["chilling_exposure_hours"] == 0.0

    # Separate ambient onion rule vs cold-stored onion rule
    m_onion_cold = compute_single_trip_thermal_metrics(1.0, 10.0, "onion", comm_cfg)
    m_onion_amb = compute_single_trip_thermal_metrics(28.0, 10.0, "onion", comm_cfg, rule_key_override="onion_ambient")
    assert m_onion_cold["degree_hours"] == 0.0
    assert m_onion_amb["degree_hours"] == 0.0


def test_spark_features_and_history_leakage() -> None:
    """Verify Spark sensor-segment degree-hours, Lost_KG/Value, and strict earlier-trip history."""
    comm_cfg = load_commodities_config()
    spark = create_spark_session("Phase4UnitTests")
    try:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            trips_csv = tmp_dir / "trips.csv"
            sensors_csv = tmp_dir / "sensors.csv"

            pd.DataFrame([
                {
                    "Trip_ID": "T1", "Route_ID": "R001", "Source": "Hosur", "Destination": "Chennai",
                    "Commodity": "tomato", "Distance_KM": 300.0, "Temperature": 25.0,
                    "Duration_Hours": 10.0, "Planned_Duration_Hours": 8.0, "Storage_Type": "open",
                    "Arrival_Quantity": 1000.0, "Quantity_Unit": "kg", "Modal_Price": 2000.0,
                    "Price_Per_KG": 20.0, "Price_Source": "Test", "Food_Loss_Percentage": 10.0,
                    "Date": "2025-01-01", "Season": "Winter", "Record_Type": "Actual", "Loss_Source": "Test",
                    "Has_Sensor_Log": True, "Sensor_Reading_Count": 2, "Sensor_Mean_Temp_C": 25.0,
                    "Sensor_Min_Temp_C": 20.0, "Sensor_Max_Temp_C": 30.0, "Sensor_Mean_Humidity_Pct": 70.0,
                    "Sensor_Record_Type": "Actual", "Sensor_Join_Method": "Trip_ID",
                },
                {
                    "Trip_ID": "T2", "Route_ID": "R001", "Source": "Hosur", "Destination": "Chennai",
                    "Commodity": "tomato", "Distance_KM": 300.0, "Temperature": 14.0,
                    "Duration_Hours": 8.0, "Planned_Duration_Hours": 8.0, "Storage_Type": "insulated",
                    "Arrival_Quantity": 2000.0, "Quantity_Unit": "kg", "Modal_Price": 2000.0,
                    "Price_Per_KG": 20.0, "Price_Source": "Test", "Food_Loss_Percentage": 20.0,
                    "Date": "2025-01-10", "Season": "Winter", "Record_Type": "Actual", "Loss_Source": "Test",
                    "Has_Sensor_Log": False, "Sensor_Reading_Count": 0, "Sensor_Mean_Temp_C": None,
                    "Sensor_Min_Temp_C": None, "Sensor_Max_Temp_C": None, "Sensor_Mean_Humidity_Pct": None,
                    "Sensor_Record_Type": None, "Sensor_Join_Method": "None",
                },
            ]).to_csv(trips_csv, index=False)

            # T1 has 2 sensor readings: 20 C (5 deg above 15) and 30 C (15 deg above 15) across 10h -> 5*5 + 15*5 = 100
            pd.DataFrame([
                {"Trip_ID": "T1", "Facility_ID": "", "Timestamp": "2025-01-01 00:00:00", "Temperature_C": 20.0, "Relative_Humidity_Percent": 70.0, "Sensor_ID": "S1", "Record_Type": "Actual"},
                {"Trip_ID": "T1", "Facility_ID": "", "Timestamp": "2025-01-01 05:00:00", "Temperature_C": 30.0, "Relative_Humidity_Percent": 70.0, "Sensor_ID": "S1", "Record_Type": "Actual"},
            ]).to_csv(sensors_csv, index=False)

            trips_df = (
                spark.read.option("header", "true").schema(INGESTED_TRIP_SCHEMA).csv(str(trips_csv))
                .withColumn("Date", F.to_date(F.col("Date"), "yyyy-MM-dd"))
                .withColumn("Quantity_KG", F.col("Arrival_Quantity"))
            )
            s_df = spark.read.option("header", "true").schema(SENSOR_LOG_SCHEMA).csv(str(sensors_csv))

            feat_df = compute_trip_features(trips_df, s_df, comm_cfg)
            rows = {r["Trip_ID"]: r for r in feat_df.collect()}

            assert rows["T1"]["Degree_Hours_Method"] == "Sensor_Segments"
            assert abs(rows["T1"]["Degree_Hours"] - 100.0) < 1e-4
            assert abs(rows["T1"]["Lost_KG"] - 100.0) < 1e-4
            assert abs(rows["T1"]["Lost_Value_INR"] - 2000.0) < 1e-2
            assert rows["T1"]["Earlier_Trip_Count"] == 0
            assert rows["T1"]["Earlier_Avg_Loss_Pct"] == 0.0

            # T2 must see ONLY T1's 10.0% loss, NOT its own 20.0%
            assert rows["T2"]["Degree_Hours_Method"] == "Trip_Summary_Fallback"
            assert rows["T2"]["Degree_Hours"] == 0.0
            assert rows["T2"]["Earlier_Trip_Count"] == 1
            assert abs(rows["T2"]["Earlier_Avg_Loss_Pct"] - 10.0) < 1e-4
    finally:
        spark.stop()


def test_full_phase4_pipeline() -> None:
    """Run Phase 4 on cleaned_trips.parquet and verify outputs."""
    summary = run_phase4()
    assert summary["trip_rows"] == 10000
    assert summary["route_commodity_rows"] > 150
    assert summary["total_lost_kg"] > 0
    assert Path(summary["trip_features_parquet"]).exists()
    assert Path(summary["route_commodity_parquet"]).exists()
    print("PHASE 4 TESTS PASSED")
    print(summary)


if __name__ == "__main__":
    test_thermal_formulas_and_commodity_rules()
    test_spark_features_and_history_leakage()
    test_full_phase4_pipeline()
