"""End-to-end offline Spark MLlib pipeline runner (Phases 2 through 9)."""

import argparse
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.analytics_and_simulation import run_phase9
from src.data_ingestion import run_phase2_ingestion
from src.fpgrowth_mining import run_phase6_fpgrowth
from src.kmeans_clustering import run_phase5_kmeans
from src.logging_utils import get_logger
from src.recommendations_and_alerts import run_phase8
from src.run_phase3 import run_phase3
from src.run_phase4 import run_phase4
from src.run_phase7 import run_phase7
from src.spark_session import load_project_config
from src.windows_hadoop import get_project_root

logger = get_logger("run_all", log_file="logs/pipeline_run_all.log")


def run_all_phases(
    include_synthetic_when_real_exists: bool = True,
    default_budget_inr: float = 1000000.0,
) -> dict:
    """Execute Phases 2 through 9 sequentially and save a combined execution summary."""
    root = get_project_root()
    cfg = load_project_config(root / "config" / "project_config.json")
    processed_dir = root / cfg["paths"]["processed_data_dir"]
    processed_dir.mkdir(parents=True, exist_ok=True)

    timings: dict[str, float] = {}
    outputs: dict[str, dict] = {}
    overall_start = time.perf_counter()

    steps = [
        ("phase2_ingestion", lambda: run_phase2_ingestion(include_synthetic_when_real_exists=include_synthetic_when_real_exists)),
        ("phase3_quality_anomalies", run_phase3),
        ("phase4_features", run_phase4),
        ("phase5_kmeans", run_phase5_kmeans),
        ("phase6_fpgrowth", run_phase6_fpgrowth),
        ("phase7_risk_confidence", run_phase7),
        ("phase8_recs_alerts", run_phase8),
        ("phase9_analytics", lambda: run_phase9(default_budget_inr=default_budget_inr)),
    ]

    for step_name, step_fn in steps:
        logger.info("Starting %s ...", step_name)
        t0 = time.perf_counter()
        outputs[step_name] = step_fn()
        elapsed = round(time.perf_counter() - t0, 2)
        timings[step_name] = elapsed
        logger.info("Finished %s in %.2fs", step_name, elapsed)

    total_seconds = round(time.perf_counter() - overall_start, 2)
    combined = {
        "status": "SUCCESS",
        "total_duration_seconds": total_seconds,
        "phase_timings_seconds": timings,
        "trip_count": outputs["phase2_ingestion"]["total_trips"],
        "clean_rows": outputs["phase3_quality_anomalies"]["quality_summary"]["clean_rows"],
        "quarantined_rows": outputs["phase3_quality_anomalies"]["quality_summary"]["quarantined_rows"],
        "anomalies_flagged": outputs["phase3_quality_anomalies"]["anomaly_summary"]["total_anomalies_flagged"],
        "kmeans_chosen_k": outputs["phase5_kmeans"]["chosen_k"],
        "kmeans_silhouette": outputs["phase5_kmeans"]["chosen_silhouette"],
        "fpgrowth_high_loss_rules": outputs["phase6_fpgrowth"]["high_loss_rules_count"],
        "total_recommendations": outputs["phase8_recs_alerts"]["total_recommendations"],
    }

    summary_path = processed_dir / "pipeline_run_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(combined, f, indent=2)

    logger.info("Full pipeline finished cleanly in %.2fs -> %s", total_seconds, summary_path)
    return combined


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run full food-loss Spark MLlib pipeline (Phases 2-9).")
    parser.add_argument("--budget", type=float, default=1000000.0, help="Default intervention budget in INR.")
    parser.add_argument(
        "--real-only-when-present",
        action="store_true",
        help="Exclude synthetic trips if valid uploaded real CSVs exist.",
    )
    args = parser.parse_args()

    res = run_all_phases(
        include_synthetic_when_real_exists=not args.real_only_when_present,
        default_budget_inr=args.budget,
    )
    print("END-TO-END PIPELINE COMPLETE")
    print(json.dumps(res, indent=2))
