"""Phase 9 tests: What-If Simulator (I3/E9), Priority (E5), Tracker (E6), Sensitivity (E7), Monitoring (E10), Route View (E12)."""

import json
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from src.analytics_and_simulation import (
    compute_90day_monitoring,
    compute_priority_and_budget_selection,
    get_route_intelligence,
    record_and_evaluate_intervention,
    run_phase9,
    simulate_what_if,
)
from src.windows_hadoop import get_project_root


def test_what_if_and_comparison() -> None:
    """Verify I3 simulator and E9 Existing vs Recommended comparison match risk unit tests & never claim food saved."""
    sim = simulate_what_if(
        commodity="tomato",
        existing_temp_c=25.0,
        existing_duration_hours=10.0,
        existing_distance_km=400.0,
        existing_storage="open",
        sim_temp_c=13.0,
        sim_duration_hours=6.0,
        sim_distance_km=400.0,
        sim_storage="insulated",
        earlier_avg_loss_pct=15.0,
        historical_avg_loss_pct=25.0,
        historical_lost_kg=1200.0,
        historical_lost_value_inr=24000.0,
    )
    assert abs(sim["existing"]["risk_score"] - 72.33) < 0.05
    assert abs(sim["simulated"]["risk_score"] - 33.0) < 0.05
    assert abs(sim["risk_score_difference"] - 39.33) < 0.05
    assert "food saved" in sim["comparison_disclaimer"].lower()
    assert "never interpret" in sim["comparison_disclaimer"].lower()


def test_priority_budget_and_tracker() -> None:
    """Verify E5 priority ranking by index per rupee and E6 intervention tracker before/after."""
    sample_recs = pd.DataFrame([
        {"Route_ID": "R001", "Commodity": "tomato", "Intervention_Type": "Preventive_Sensor_Monitoring",
         "Current_Risk_Score": 80.0, "Total_Quantity_KG": 10000.0, "Avg_Price_Per_KG": 20.0},
        {"Route_ID": "R002", "Commodity": "mango", "Intervention_Type": "Cold_Chain_Storage_Upgrade",
         "Current_Risk_Score": 85.0, "Total_Quantity_KG": 5000.0, "Avg_Price_Per_KG": 40.0},
    ])
    ranked, bsum = compute_priority_and_budget_selection(sample_recs, budget_inr=100000.0)
    assert ranked.iloc[0]["Route_ID"] == "R001"
    assert bsum["selected_count"] == 1
    assert "not a predicted" in bsum["disclaimer"].lower()

    with tempfile.TemporaryDirectory() as tmp:
        tracker_csv = Path(tmp) / "tracker.csv"
        trips_mock = pd.DataFrame([
            {"Route_ID": "R001", "Commodity": "tomato", "Season": "Summer", "Date": "2025-03-10", "Food_Loss_Percentage": 30.0, "Alert_Count": 2},
            {"Route_ID": "R001", "Commodity": "tomato", "Season": "Summer", "Date": "2025-04-20", "Food_Loss_Percentage": 18.0, "Alert_Count": 1},
            {"Route_ID": "R001", "Commodity": "tomato", "Season": "Winter", "Date": "2025-01-15", "Food_Loss_Percentage": 5.0, "Alert_Count": 0},
        ])
        updated, entry = record_and_evaluate_intervention(
            trips_df=trips_mock,
            tracker_csv=tracker_csv,
            route_id="R001",
            commodity="tomato",
            season="Summer",
            intervention_type="Pre_Cooling_And_Temp_Control",
            intervention_date="2025-04-01",
            description="Added pre-cooling at origin packhouse",
        )
        assert len(updated) == 1
        assert entry["Avg_Loss_Before_Pct"] == 30.0
        assert entry["Avg_Loss_After_Pct"] == 18.0
        assert entry["Loss_Change_Pct"] == -12.0
        assert "no causation" in entry["Causation_Note"].lower()


def test_monitoring_rules() -> None:
    """Verify E10 90-day Worsening (+5 up) / Improving (-5 down) / Stable logic."""
    rows = [
        {"Trip_ID": "1", "Route_ID": "R_WORSE", "Source": "A", "Destination": "B", "Date": "2025-12-01",
         "Risk_Score": 60.0, "Temperature": 25.0, "Duration_Hours": 10.0, "Food_Loss_Percentage": 20.0},
        {"Trip_ID": "2", "Route_ID": "R_WORSE", "Source": "A", "Destination": "B", "Date": "2025-08-01",
         "Risk_Score": 50.0, "Temperature": 22.0, "Duration_Hours": 9.0, "Food_Loss_Percentage": 15.0},
        {"Trip_ID": "3", "Route_ID": "R_IMPR", "Source": "A", "Destination": "B", "Date": "2025-12-01",
         "Risk_Score": 40.0, "Temperature": 14.0, "Duration_Hours": 8.0, "Food_Loss_Percentage": 10.0},
        {"Trip_ID": "4", "Route_ID": "R_IMPR", "Source": "A", "Destination": "B", "Date": "2025-08-01",
         "Risk_Score": 55.0, "Temperature": 22.0, "Duration_Hours": 12.0, "Food_Loss_Percentage": 20.0},
    ]
    mon = compute_90day_monitoring(pd.DataFrame(rows), pd.DataFrame())
    statuses = dict(zip(mon["Route_ID"], mon["Monitoring_Status"]))
    assert statuses["R_WORSE"] == "Worsening"
    assert statuses["R_IMPR"] == "Improving"


def test_full_phase9_and_route_intelligence() -> None:
    """Run full Phase 9 pipeline and verify E12 Route Intelligence view."""
    summary = run_phase9()
    root = get_project_root()
    processed_dir = root / "data" / "processed"

    assert (processed_dir / "priority_recommendations.csv").is_file()
    assert (processed_dir / "weight_sensitivity.csv").is_file()
    assert (processed_dir / "route_monitoring_90d.csv").is_file()
    assert (processed_dir / "model_trust_report.json").is_file()
    assert (processed_dir / "loss_by_month.csv").is_file()

    intel = get_route_intelligence("R067", root)
    assert intel["route_id"] == "R067"
    assert len(intel["trips"]) > 0
    assert len(intel["recommendations"]) > 0
    assert len(intel["patterns"]) > 0

    print("PHASE 9 TESTS PASSED")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    test_what_if_and_comparison()
    test_priority_budget_and_tracker()
    test_monitoring_rules()
    test_full_phase9_and_route_intelligence()
