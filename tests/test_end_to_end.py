"""Phase 11 End-to-End Test Suite: verifies full pipeline execution, ML/risk invariants, and 14-page dashboard."""

import json
import sys
import tempfile
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dashboard.app import PAGES
from dashboard.data_loader import load_all_dashboard_data
from src.analytics_and_simulation import get_route_intelligence, record_and_evaluate_intervention, simulate_what_if
from src.feature_engineering import compute_single_trip_thermal_metrics, load_commodities_config
from src.risk_and_confidence import compute_single_trip_risk, load_risk_config
from src.run_all import run_all_phases
from tests.test_phase10_dashboard import test_streamlit_server_http_probe


def test_full_pipeline_and_artifacts() -> None:
    """Run Phases 2-9 sequentially via run_all_phases and validate every saved model and output."""
    summary = run_all_phases()
    assert summary["status"] == "SUCCESS"
    assert summary["trip_count"] == 10000
    assert summary["clean_rows"] == 10000
    assert summary["quarantined_rows"] == 0
    assert summary["anomalies_flagged"] > 0
    assert 2 <= summary["kmeans_chosen_k"] <= 10
    assert summary["fpgrowth_high_loss_rules"] >= 5
    assert summary["total_recommendations"] == 900

    proc = PROJECT_ROOT / "data" / "processed"
    models = PROJECT_ROOT / "models"
    expected_dirs = [
        proc / "fao_reference_ranges.parquet",
        proc / "sensor_logs.parquet",
        proc / "ingested_trips.parquet",
        proc / "cleaned_trips.parquet",
        proc / "trip_features.parquet",
        proc / "route_commodity_features.parquet",
        proc / "route_commodity_clustered.parquet",
        proc / "trips_clustered.parquet",
        proc / "fpgrowth_rules.parquet",
        proc / "trips_scored.parquet",
        proc / "route_profiles.parquet",
        proc / "alerts.parquet",
        proc / "recommendations.parquet",
        models / "kmeans" / "kmeans_pipeline_model",
        models / "fpgrowth" / "fpgrowth_model",
    ]
    for p in expected_dirs:
        assert p.exists(), f"Missing expected Parquet/model directory: {p}"
    print(f"Full pipeline (Phases 2-9) verified in {summary['total_duration_seconds']}s with all 15 Parquet/model outputs.")


def test_formula_and_domain_invariants() -> None:
    """Verify mandatory risk formulas, thermal rules, FP-Growth filtering, and safe wording guarantees."""
    risk_cfg = load_risk_config()
    comm_cfg = load_commodities_config()

    # Exact unit tests from specification
    r1 = compute_single_trip_risk("tomato", 25.0, 10.0, 400.0, "open", 15.0, risk_cfg=risk_cfg, comm_cfg=comm_cfg)
    assert round(r1["risk_score"], 1) == 72.3 and r1["risk_band"] == "High", f"Unexpected r1: {r1}"
    r2 = compute_single_trip_risk("tomato", 13.0, 6.0, 400.0, "insulated", 15.0, risk_cfg=risk_cfg, comm_cfg=comm_cfg)
    assert round(r2["risk_score"], 1) == 33.0 and r2["risk_band"] == "Medium", f"Unexpected r2: {r2}"

    # E2 & E3 sanity check
    therm = compute_single_trip_thermal_metrics(25.0, 10.0, "tomato", comm_cfg)
    assert therm["degree_hours"] == 100.0 and therm["shelf_life_used_pct"] > 0.0

    # I3 / E9 What-If comparison disclaimer
    sim = simulate_what_if("tomato", 25.0, 10.0, 400.0, "open", 13.0, 6.0, 400.0, "insulated", 15.0)
    assert sim["risk_score_difference"] > 35.0
    assert "never" in sim["comparison_disclaimer"].lower() or "not" in sim["comparison_disclaimer"].lower()

    # Inspect loaded dashboard outputs
    data = load_all_dashboard_data()
    assert len(PAGES) == 14
    trips = data["trips"]
    recs = data["recommendations"]
    rules = data["fpg_rules"]
    als = data["als_status"]

    assert (trips["Alert_Mode"] == "Demonstration monitoring (Synthetic/Historical)").all()
    assert (rules["consequent_str"] == "loss=high").all()
    assert (rules["lift"] > 1.0).all()
    assert als["als_executed"] is False
    assert not recs["Problem"].str.contains("optimal", case=False, na=False).any()
    assert not recs["Reason"].str.contains("optimal", case=False, na=False).any()

    # E6 temporary CSV intervention log test (does not pollute live tracker)
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_csv = Path(tmpdir) / "tmp_tracker.csv"
        first_route = str(data["route_profiles"].iloc[0]["Route_ID"])
        df_after, entry = record_and_evaluate_intervention(
            trips_df=trips,
            tracker_csv=tmp_csv,
            route_id=first_route,
            commodity="tomato",
            season="Summer",
            intervention_type="Refrigerated_Transport",
            intervention_date="2025-06-01",
            description="End-to-end verification log entry",
        )
        assert tmp_csv.is_file() and len(df_after) == 1
        assert "no causation" in entry["Causation_Note"].lower()

    # E12 Single Route Intelligence view check
    intel = get_route_intelligence(str(data["route_profiles"].iloc[0]["Route_ID"]), PROJECT_ROOT)
    assert len(intel["trips"]) > 0 and len(intel["recommendations"]) > 0
    print("Formula, FP-Growth, ALS, Simulation, Intervention CSV, and Route Intelligence invariants PASSED.")


if __name__ == "__main__":
    test_full_pipeline_and_artifacts()
    test_formula_and_domain_invariants()
    test_streamlit_server_http_probe()
    print("ALL PHASE 11 END-TO-END TESTS PASSED")
