"""Phase 3 tests: Quality Gate quarantine checks, IQR/Z-score anomaly flagging, and full run."""

import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
from pyspark.sql import functions as F

from src.anomaly_detector import detect_anomalies
from src.quality_gate import apply_quality_gate
from src.run_phase3 import run_phase3
from src.schemas import INGESTED_TRIP_SCHEMA
from src.spark_session import create_spark_session, load_project_config
from src.windows_hadoop import get_project_root


def test_quality_gate_and_anomalies_unit() -> None:
    """Test E1 quarantine rules and E11 anomaly detection (never deleting rows)."""
    root = get_project_root()
    cfg = load_project_config(root / "config" / "project_config.json")
    spark = create_spark_session("Phase3UnitTests")
    try:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_csv = Path(tmp) / "unit_trips.csv"
            rows = []
            # 18 normal baseline rows so IQR & Z-score have stable distributions
            for i in range(1, 19):
                rows.append({
                    "Trip_ID": f"OK_{i:02d}", "Route_ID": "R001", "Source": "Hosur", "Destination": "Chennai",
                    "Commodity": "tomato", "Distance_KM": 300.0, "Temperature": 14.0 + (i % 3) * 0.5,
                    "Duration_Hours": 8.0 + (i % 2) * 0.5, "Planned_Duration_Hours": 8.0,
                    "Storage_Type": "refrigerated", "Arrival_Quantity": 5000.0, "Quantity_Unit": "kg",
                    "Modal_Price": 1800.0, "Price_Per_KG": 18.0, "Price_Source": "Test",
                    "Food_Loss_Percentage": 4.0 + (i % 3) * 0.5, "Date": "2025-05-10", "Season": "Summer",
                    "Record_Type": "Actual", "Loss_Source": "Test", "Has_Sensor_Log": True,
                    "Sensor_Reading_Count": 3, "Sensor_Mean_Temp_C": 14.2, "Sensor_Min_Temp_C": 13.8,
                    "Sensor_Max_Temp_C": 14.6, "Sensor_Mean_Humidity_Pct": 75.0,
                    "Sensor_Record_Type": "Actual", "Sensor_Join_Method": "Trip_ID",
                })

            # Valid anomaly rows (must pass quality gate AND be flagged, NEVER deleted)
            rows.append({
                "Trip_ID": "ANOM_SPIKE", "Route_ID": "R001", "Source": "Hosur", "Destination": "Chennai",
                "Commodity": "tomato", "Distance_KM": 300.0, "Temperature": 45.0,
                "Duration_Hours": 55.0, "Planned_Duration_Hours": 8.0,
                "Storage_Type": "open", "Arrival_Quantity": 25000.0, "Quantity_Unit": "kg",
                "Modal_Price": 1800.0, "Price_Per_KG": 18.0, "Price_Source": "Test",
                "Food_Loss_Percentage": 58.0, "Date": "2025-05-10", "Season": "Summer",
                "Record_Type": "Synthetic", "Loss_Source": "Test", "Has_Sensor_Log": True,
                "Sensor_Reading_Count": 3, "Sensor_Mean_Temp_C": 18.0, "Sensor_Min_Temp_C": 17.0,
                "Sensor_Max_Temp_C": 19.0, "Sensor_Mean_Humidity_Pct": 75.0,
                "Sensor_Record_Type": "Synthetic", "Sensor_Join_Method": "Trip_ID",
            })

            # Bad rows that MUST be quarantined
            bad_specs = [
                ("BAD_DUP", {"Trip_ID": "OK_01"}),
                ("BAD_TEMP", {"Temperature": 95.0}),
                ("BAD_DIST", {"Distance_KM": -15.0}),
                ("BAD_UNIT", {"Quantity_Unit": "liters"}),
                ("BAD_QTY", {"Arrival_Quantity": -100.0}),
                ("BAD_MISSING", {"Source": ""}),
            ]
            for tag, overrides in bad_specs:
                base = dict(rows[0])
                base["Trip_ID"] = tag
                base.update(overrides)
                rows.append(base)

            pd.DataFrame(rows).to_csv(tmp_csv, index=False)
            df = (
                spark.read.option("header", "true").schema(INGESTED_TRIP_SCHEMA).csv(str(tmp_csv))
                .withColumn("Date", F.to_date(F.col("Date"), "yyyy-MM-dd"))
            )

            clean_df, q_df, q_sum = apply_quality_gate(df, cfg)
            assert q_sum["clean_rows"] == 19, f"Expected 19 clean rows, got {q_sum['clean_rows']}"
            assert q_sum["quarantined_rows"] == 6, f"Expected 6 quarantined rows, got {q_sum['quarantined_rows']}"
            assert q_sum["actual_count"] == 18 and q_sum["synthetic_count"] == 1
            assert q_sum["rule_counts"]["duplicate_trip_id"] == 1
            assert q_sum["rule_counts"]["impossible_temperature"] == 1
            assert q_sum["rule_counts"]["invalid_or_negative_distance"] == 1
            assert q_sum["rule_counts"]["wrong_quantity_unit"] == 1
            assert q_sum["rule_counts"]["invalid_quantity"] == 1
            assert q_sum["rule_counts"]["missing_required_value"] == 1

            q_reasons = {r["Trip_ID"]: r["Quarantine_Reason"] for r in q_df.collect()}
            assert "duplicate_trip_id" in q_reasons["OK_01"]
            assert "impossible_temperature" in q_reasons["BAD_TEMP"]
            assert "invalid_or_negative_distance" in q_reasons["BAD_DIST"]
            assert "wrong_quantity_unit" in q_reasons["BAD_UNIT"]
            assert "invalid_quantity" in q_reasons["BAD_QTY"]
            assert "missing_required_value" in q_reasons["BAD_MISSING"]

            anom_df, a_sum = detect_anomalies(clean_df, cfg)
            assert anom_df.count() == 19, "Anomaly detection must NEVER delete rows!"
            anom_row = anom_df.filter(F.col("Trip_ID") == "ANOM_SPIKE").collect()[0]
            assert anom_row["Is_Anomaly"] is True
            assert anom_row["Anomaly_Temp_Spike"] is True
            assert anom_row["Anomaly_Long_Duration"] is True
            assert anom_row["Anomaly_Odd_Quantity"] is True
            assert anom_row["Anomaly_Odd_Loss"] is True
            assert anom_row["Anomaly_Inconsistent_Sensor"] is True
    finally:
        spark.stop()


def test_full_phase3_pipeline() -> None:
    """Run Phase 3 on the 10,000-row ingested dataset and validate Parquet & JSON outputs."""
    out = run_phase3()
    q_sum = out["quality_summary"]
    a_sum = out["anomaly_summary"]
    assert q_sum["total_input_rows"] == 10000
    assert q_sum["clean_rows"] + q_sum["quarantined_rows"] == 10000
    assert a_sum["rows_deleted"] == 0
    assert a_sum["total_rows_checked"] == q_sum["clean_rows"]
    assert Path(out["cleaned_parquet"]).exists()
    print("PHASE 3 TESTS PASSED")
    print("Clean rows:", q_sum["clean_rows"], "| Quarantined:", q_sum["quarantined_rows"])
    print("Actual-to-Synthetic ratio:", q_sum["actual_to_synthetic_ratio"])
    print("Anomalies flagged (0 deleted):", a_sum["total_anomalies_flagged"])


if __name__ == "__main__":
    test_quality_gate_and_anomalies_unit()
    test_full_phase3_pipeline()
