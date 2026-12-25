"""Phase 7 tests: verifies exact risk formula unit tests (72.3 High, 33 Medium), E8 confidence deductions, and full run."""

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.feature_engineering import load_commodities_config
from src.risk_and_confidence import (
    compute_single_trip_confidence,
    compute_single_trip_risk,
    load_risk_config,
)
from src.run_phase7 import run_phase7


def test_required_risk_unit_cases() -> None:
    """Verify the two mandatory risk formula unit tests from the project specification."""
    risk_cfg = load_risk_config()
    comm_cfg = load_commodities_config()

    # Case 1: tomato, 25 C, 10 h, 400 km, open, history 15% = 72.3 High (exact 72.33)
    res_high = compute_single_trip_risk(
        commodity="tomato",
        temp_c=25.0,
        duration_hours=10.0,
        distance_km=400.0,
        storage_type="open",
        earlier_avg_loss_pct=15.0,
        risk_cfg=risk_cfg,
        comm_cfg=comm_cfg,
    )
    assert abs(res_high["risk_score"] - 72.33) < 0.05, f"Expected ~72.33, got {res_high['risk_score']}"
    assert res_high["risk_band"] == "High", f"Expected High, got {res_high['risk_band']}"
    assert "Temp outside" in res_high["risk_reasons"]

    # Case 2: Same trip at 13 C, 6 h, insulated = 33 Medium
    res_med = compute_single_trip_risk(
        commodity="tomato",
        temp_c=13.0,
        duration_hours=6.0,
        distance_km=400.0,
        storage_type="insulated",
        earlier_avg_loss_pct=15.0,
        risk_cfg=risk_cfg,
        comm_cfg=comm_cfg,
    )
    assert abs(res_med["risk_score"] - 33.0) < 0.05, f"Expected 33.0, got {res_med['risk_score']}"
    assert res_med["risk_band"] == "Medium", f"Expected Medium, got {res_med['risk_band']}"


def test_data_confidence_deductions() -> None:
    """Verify E8 Data Confidence deductions and High/Medium/Low band cutoffs."""
    risk_cfg = load_risk_config()

    c_high = compute_single_trip_confidence(
        record_type="Actual", has_sensor_log=True, earlier_trip_count=10,
        missing_fields_count=0, quality_flag_count=0, is_anomaly=False, risk_cfg=risk_cfg,
    )
    assert c_high["confidence_score"] == 100.0 and c_high["confidence_band"] == "High"
    assert c_high["is_probability"] is False

    c_med = compute_single_trip_confidence(
        record_type="Synthetic", has_sensor_log=True, earlier_trip_count=10,
        missing_fields_count=0, quality_flag_count=0, is_anomaly=False, risk_cfg=risk_cfg,
    )
    assert c_med["confidence_score"] == 65.0 and c_med["confidence_band"] == "Medium"
    assert "Synthetic data: -35" in c_med["deductions_text"]

    c_low = compute_single_trip_confidence(
        record_type="Synthetic", has_sensor_log=False, earlier_trip_count=2,
        missing_fields_count=1, quality_flag_count=1, is_anomaly=True, risk_cfg=risk_cfg,
    )
    assert c_low["confidence_score"] < 50.0 and c_low["confidence_band"] == "Low"


def test_full_phase7_pipeline() -> None:
    """Run Phase 7 on 10,000 clustered trips and validate Parquet & summary outputs."""
    summary = run_phase7()
    assert summary["total_scored_trips"] == 10000
    assert summary["total_routes"] == 150
    assert Path(summary["trips_scored_parquet"]).exists()
    assert Path(summary["route_profiles_parquet"]).exists()
    print("PHASE 7 TESTS PASSED")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    test_required_risk_unit_cases()
    test_data_confidence_deductions()
    test_full_phase7_pipeline()
