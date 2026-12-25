"""Phase 7 runner: scores Risk (I1) and Data Confidence (E8) on clustered trips and route profiles."""

import json

from pyspark.sql import functions as F

from src.logging_utils import get_logger
from src.risk_and_confidence import (
    build_route_risk_summary,
    load_risk_config,
    score_trips_risk_and_confidence,
)
from src.spark_session import create_spark_session, load_project_config
from src.windows_hadoop import get_project_root

logger = get_logger("phase7_runner", log_file="logs/phase7_risk.log")


def run_phase7() -> dict:
    """Load trips_clustered.parquet, compute Risk & Confidence scores, and save outputs."""
    root = get_project_root()
    cfg = load_project_config(root / "config" / "project_config.json")
    risk_cfg = load_risk_config(root / "config" / "risk_config.json")
    processed_dir = root / cfg["paths"]["processed_data_dir"]

    in_parquet = processed_dir / "trips_clustered.parquet"
    if not in_parquet.exists():
        raise FileNotFoundError(f"Missing Phase 5 output: {in_parquet}. Run Phase 5 first.")

    spark = create_spark_session("Phase7RiskAndConfidence")
    try:
        trips_df = spark.read.parquet(str(in_parquet))
        scored_df = score_trips_risk_and_confidence(trips_df, risk_cfg)

        trips_out = processed_dir / "trips_scored.parquet"
        scored_df.write.mode("overwrite").parquet(str(trips_out))

        route_profiles_df = build_route_risk_summary(scored_df, risk_cfg)
        route_out = processed_dir / "route_profiles.parquet"
        route_profiles_df.write.mode("overwrite").parquet(str(route_out))
        route_profiles_df.toPandas().to_csv(processed_dir / "route_profiles.csv", index=False)

        band_counts = {
            r["Risk_Band"]: int(r["count"])
            for r in scored_df.groupBy("Risk_Band").count().collect()
        }
        conf_counts = {
            r["Confidence_Band"]: int(r["count"])
            for r in scored_df.groupBy("Confidence_Band").count().collect()
        }
        route_band_counts = {
            r["Route_Risk_Band"]: int(r["count"])
            for r in route_profiles_df.groupBy("Route_Risk_Band").count().collect()
        }
        avg_row = scored_df.agg(
            F.round(F.avg("Risk_Score"), 2).alias("avg_risk"),
            F.round(F.avg("Confidence_Score"), 2).alias("avg_conf"),
        ).collect()[0]

        summary = {
            "total_scored_trips": int(scored_df.count()),
            "total_routes": int(route_profiles_df.count()),
            "avg_trip_risk_score": float(avg_row["avg_risk"] or 0.0),
            "avg_trip_confidence_score": float(avg_row["avg_conf"] or 0.0),
            "trip_risk_bands": band_counts,
            "route_risk_bands": route_band_counts,
            "trip_confidence_bands": conf_counts,
            "confidence_note": risk_cfg["data_confidence"]["note"],
            "trips_scored_parquet": str(trips_out),
            "route_profiles_parquet": str(route_out),
        }
        with (processed_dir / "risk_confidence_summary.json").open("w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

        logger.info("Phase 7 Risk & Confidence complete: %s", summary)
        return summary
    finally:
        spark.stop()


if __name__ == "__main__":
    out = run_phase7()
    print("PHASE 7 RISK & CONFIDENCE COMPLETE")
    print(json.dumps(out, indent=2))
