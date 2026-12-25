"""Phase 2 tests: FAO extraction, strict Agmarknet/sensor joins, CSV upload validation, and Parquet ingestion."""

import shutil
import sys
import tempfile
from datetime import date, datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
from pyspark.sql import functions as F

from src.data_ingestion import (
    join_agmarknet_strict,
    join_sensor_logs_strict,
    run_phase2_ingestion,
    validate_uploaded_trips_csv,
)
from src.schemas import AGMARKNET_SCHEMA, SENSOR_LOG_SCHEMA, TRIP_RAW_SCHEMA
from src.spark_session import create_spark_session
from src.synthetic_generator import generate_synthetic_datasets
from src.windows_hadoop import get_project_root


def test_synthetic_reproducibility() -> None:
    """Verify fixed seed 42 produces identical rows across runs."""
    df1, s1 = generate_synthetic_datasets(n_trips=25, n_routes=5, seed=42)
    df2, s2 = generate_synthetic_datasets(n_trips=25, n_routes=5, seed=42)
    assert df1.equals(df2), "Synthetic trip generator is not reproducible for seed 42!"
    assert s1.equals(s2), "Synthetic sensor generator is not reproducible for seed 42!"
    assert (df1["Record_Type"] == "Synthetic").all()


def test_upload_validation() -> None:
    """Verify CSV upload validator catches missing columns and accepts valid template format."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        bad_csv = tmp_dir / "bad.csv"
        bad_csv.write_text("Trip_ID,Route_ID\nT1,R1\n", encoding="utf-8")
        ok, errs = validate_uploaded_trips_csv(bad_csv)
        assert not ok and "Missing required columns" in errs[0]

        root = get_project_root()
        sample = pd.read_csv(root / "data" / "raw" / "synthetic_trip_records_10000.csv", nrows=3)
        good_csv = tmp_dir / "good.csv"
        sample.to_csv(good_csv, index=False)
        ok_good, errs_good = validate_uploaded_trips_csv(good_csv)
        assert ok_good and errs_good == []


def test_strict_joins_and_full_ingestion() -> None:
    """Verify Agmarknet and sensor joins never force unmatched records, then run full ingestion."""
    spark = create_spark_session("Phase2Tests")
    try:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            trips_csv = tmp_dir / "trips.csv"
            ag_csv = tmp_dir / "agmarknet.csv"
            sensors_csv = tmp_dir / "sensors.csv"

            pd.DataFrame([
                {
                    "Trip_ID": "T_MATCH", "Route_ID": "R001", "Source": "Hosur", "Destination": "Chennai",
                    "Commodity": "tomato", "Distance_KM": 310.0, "Temperature": 20.0,
                    "Duration_Hours": 8.0, "Planned_Duration_Hours": 7.0, "Storage_Type": "open",
                    "Arrival_Quantity": 5000.0, "Quantity_Unit": "kg", "Modal_Price": None,
                    "Food_Loss_Percentage": 15.0, "Date": "2026-12-23", "Season": "Post-monsoon",
                    "Record_Type": "Actual", "Loss_Source": "Field log",
                },
                {
                    "Trip_ID": "T_NOMATCH_MKT", "Route_ID": "R002", "Source": "Hosur", "Destination": "Madurai",
                    "Commodity": "tomato", "Distance_KM": 310.0, "Temperature": 20.0,
                    "Duration_Hours": 8.0, "Planned_Duration_Hours": 7.0, "Storage_Type": "open",
                    "Arrival_Quantity": 5000.0, "Quantity_Unit": "kg", "Modal_Price": None,
                    "Food_Loss_Percentage": 15.0, "Date": "2026-12-23", "Season": "Post-monsoon",
                    "Record_Type": "Actual", "Loss_Source": "Field log",
                },
                {
                    "Trip_ID": "T_FAC_SENSOR", "Route_ID": "R003", "Source": "Erode", "Destination": "Coimbatore",
                    "Commodity": "onion", "Distance_KM": 100.0, "Temperature": 5.0,
                    "Duration_Hours": 4.0, "Planned_Duration_Hours": 4.0, "Storage_Type": "refrigerated",
                    "Arrival_Quantity": 4000.0, "Quantity_Unit": "kg", "Modal_Price": None,
                    "Food_Loss_Percentage": 3.0, "Date": "2026-12-23", "Season": "Post-monsoon",
                    "Record_Type": "Actual", "Loss_Source": "Field log",
                },
            ]).to_csv(trips_csv, index=False)

            pd.DataFrame([
                {
                    "Commodity": "tomato", "Market": "Chennai", "Date": "2026-12-23",
                    "Modal_Price": 1800.0, "Price_Unit": "Rs/Quintal", "Price_Source": "Agmarknet test",
                }
            ]).to_csv(ag_csv, index=False)

            pd.DataFrame([
                {
                    "Trip_ID": "T_MATCH", "Facility_ID": "", "Timestamp": "2026-12-23 02:00:00",
                    "Temperature_C": 21.5, "Relative_Humidity_Percent": 72.0, "Sensor_ID": "S1", "Record_Type": "Actual",
                },
                {
                    "Trip_ID": "", "Facility_ID": "Coimbatore", "Timestamp": "2026-12-23 03:00:00",
                    "Temperature_C": 4.2, "Relative_Humidity_Percent": 65.0, "Sensor_ID": "S2", "Record_Type": "Actual",
                },
            ]).to_csv(sensors_csv, index=False)

            trips_df = (
                spark.read.option("header", "true").schema(TRIP_RAW_SCHEMA).csv(str(trips_csv))
                .withColumn("Date", F.to_date(F.col("Date"), "yyyy-MM-dd"))
            )
            ag_df = spark.read.option("header", "true").schema(AGMARKNET_SCHEMA).csv(str(ag_csv))
            s_df = spark.read.option("header", "true").schema(SENSOR_LOG_SCHEMA).csv(str(sensors_csv))

            p_joined = {r["Trip_ID"]: r for r in join_agmarknet_strict(trips_df, ag_df).collect()}
            assert p_joined["T_MATCH"]["Modal_Price"] == 1800.0
            assert p_joined["T_MATCH"]["Price_Per_KG"] == 18.0
            assert p_joined["T_NOMATCH_MKT"]["Modal_Price"] is None, "Forced Agmarknet join occurred!"

            s_joined = {r["Trip_ID"]: r for r in join_sensor_logs_strict(trips_df, s_df).collect()}
            assert s_joined["T_MATCH"]["Has_Sensor_Log"] is True
            assert s_joined["T_MATCH"]["Sensor_Join_Method"] == "Trip_ID"
            assert s_joined["T_FAC_SENSOR"]["Has_Sensor_Log"] is True
            assert s_joined["T_FAC_SENSOR"]["Sensor_Join_Method"] == "Facility_ID+Time_Window"
            assert s_joined["T_NOMATCH_MKT"]["Has_Sensor_Log"] is False
    finally:
        spark.stop()

    summary = run_phase2_ingestion()
    assert summary["total_trips"] == 10000, f"Expected 10000 trips, got {summary['total_trips']}"
    assert summary["total_sensors"] == 30000, f"Expected 30000 sensors, got {summary['total_sensors']}"
    assert summary["fao_reference_rows"] == 12, f"Expected 12 FAO rows (6 commodities x 2 scopes), got {summary['fao_reference_rows']}"
    assert Path(summary["ingested_parquet"]).exists()
    print("PHASE 2 TESTS PASSED")
    print(summary)


if __name__ == "__main__":
    test_synthetic_reproducibility()
    test_upload_validation()
    test_strict_joins_and_full_ingestion()
