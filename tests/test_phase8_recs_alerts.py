"""Phase 8 tests: Alert labeling (Real-Time vs Demonstration), I7 recommendation fields, and full run."""

import json
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from src.recommendations_and_alerts import generate_alerts, run_phase8
from src.spark_session import create_spark_session
from src.windows_hadoop import get_project_root


def test_alert_mode_labeling() -> None:
    """Verify 'Real-Time' is used ONLY when Actual trip + Actual sensor log exist."""
    spark = create_spark_session("Phase8AlertUnitTest")
    try:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_csv = Path(tmp) / "alerts_unit.csv"
            pd.DataFrame([
                {
                    "Trip_ID": "T_REAL", "Record_Type": "Actual", "Has_Sensor_Log": True,
                    "Sensor_Record_Type": "Actual", "Temp_Exceeds_Limit": True,
                    "Is_Over_Planned_Duration": True, "Is_High_Loss_Cluster": False,
                },
                {
                    "Trip_ID": "T_SYNTH", "Record_Type": "Synthetic", "Has_Sensor_Log": True,
                    "Sensor_Record_Type": "Synthetic", "Temp_Exceeds_Limit": True,
                    "Is_Over_Planned_Duration": False, "Is_High_Loss_Cluster": True,
                },
                {
                    "Trip_ID": "T_NOSENS", "Record_Type": "Actual", "Has_Sensor_Log": False,
                    "Sensor_Record_Type": None, "Temp_Exceeds_Limit": False,
                    "Is_Over_Planned_Duration": True, "Is_High_Loss_Cluster": False,
                },
            ]).to_csv(tmp_csv, index=False)

            df = spark.read.option("header", "true").option("inferSchema", "true").csv(str(tmp_csv))
            alerts_df, _ = generate_alerts(df)
            res = {r["Trip_ID"]: r for r in alerts_df.collect()}

            assert res["T_REAL"]["Alert_Mode"] == "Real-Time (Actual Live Sensor)"
            assert res["T_REAL"]["Alert_Severity"] == "High"
            assert res["T_SYNTH"]["Alert_Mode"] == "Demonstration monitoring (Synthetic/Historical)"
            assert res["T_NOSENS"]["Alert_Mode"] == "Demonstration monitoring (Synthetic/Historical)"
    finally:
        spark.stop()


def test_full_phase8_pipeline() -> None:
    """Run Phase 8 and verify all 900 recommendations & 10,000 alert rows satisfy I2/I6/I7."""
    summary = run_phase8()
    root = get_project_root()
    recs_df = pd.read_csv(root / "data" / "processed" / "recommendations.csv")

    assert len(recs_df) == 900
    for col in ["Problem", "Features", "Pattern", "Reason", "Expected_Improvement"]:
        assert recs_df[col].notna().all() and (recs_df[col].str.len() > 10).all(), f"Empty {col} found!"

    # Ensure we never claim a route is optimal or present risk reduction as food saved
    combined_text = (recs_df["Expected_Improvement"] + " " + recs_df["Alternative_Route_Note"]).str.lower()
    assert not combined_text.str.contains("is optimal").any()
    assert recs_df["Expected_Improvement"].str.contains("NOT a measured food-saved").all()

    assert summary["alerts_summary"]["total_trips"] == 10000
    assert summary["alerts_summary"]["realtime_sensor_alerts"] == 0
    assert summary["alerts_summary"]["demonstration_alerts"] == 10000
    print("PHASE 8 TESTS PASSED")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    test_alert_mode_labeling()
    test_full_phase8_pipeline()
