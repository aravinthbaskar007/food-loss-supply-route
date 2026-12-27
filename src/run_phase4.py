"""Phase 4 runner: engineers trip features (degree-hours, shelf life, economic impact) and route-commodity profiles."""

import json

from pyspark.sql import functions as F

from src.feature_engineering import (
    build_route_commodity_profiles,
    compute_trip_features,
    load_commodities_config,
)
from src.logging_utils import get_logger
from src.spark_session import create_spark_session, load_project_config
from src.windows_hadoop import get_project_root

logger = get_logger("phase4_runner", log_file="logs/phase4_features.log")


def run_phase4() -> dict:
    """Load cleaned_trips.parquet & sensor_logs.parquet, compute Phase 4 features, and save outputs."""
    root = get_project_root()
    cfg = load_project_config(root / "config" / "project_config.json")
    comm_cfg = load_commodities_config(root / "config" / "commodities_config.json")
    processed_dir = root / cfg["paths"]["processed_data_dir"]

    cleaned_parquet = processed_dir / "cleaned_trips.parquet"
    sensors_parquet = processed_dir / "sensor_logs.parquet"
    if not cleaned_parquet.exists():
        raise FileNotFoundError(f"Missing Phase 3 output: {cleaned_parquet}. Run Phase 3 first.")

    spark = create_spark_session("Phase4FeatureEngineering")
    try:
        cleaned_df = spark.read.parquet(str(cleaned_parquet))
        sensors_df = spark.read.parquet(str(sensors_parquet)) if sensors_parquet.exists() else None

        trip_feat_df = compute_trip_features(cleaned_df, sensors_df, comm_cfg)
        trip_feat_out = processed_dir / "trip_features.parquet"
        trip_feat_df.write.mode("overwrite").parquet(str(trip_feat_out))

        route_comm_df = build_route_commodity_profiles(trip_feat_df)
        route_comm_out = processed_dir / "route_commodity_features.parquet"
        route_comm_df.write.mode("overwrite").parquet(str(route_comm_out))

        agg_row = trip_feat_df.agg(
            F.count("*").alias("trip_rows"),
            F.round(F.avg("Degree_Hours"), 2).alias("avg_degree_hours"),
            F.round(F.avg("Shelf_Life_Used_Pct"), 3).alias("avg_shelf_life_used_pct"),
            F.sum(F.when(F.col("Shelf_Life_Estimate_Incomplete"), 1).otherwise(0)).alias("chilling_incomplete_trips"),
            F.round(F.sum("Lost_KG"), 2).alias("total_lost_kg"),
            F.round(F.sum("Lost_Value_INR"), 2).alias("total_lost_value_inr"),
        ).collect()[0]

        summary = {
            "trip_rows": int(agg_row["trip_rows"] or 0),
            "route_commodity_rows": int(route_comm_df.count()),
            "avg_degree_hours": float(agg_row["avg_degree_hours"] or 0.0),
            "avg_shelf_life_used_pct": float(agg_row["avg_shelf_life_used_pct"] or 0.0),
            "chilling_incomplete_trips": int(agg_row["chilling_incomplete_trips"] or 0),
            "total_lost_kg": float(agg_row["total_lost_kg"] or 0.0),
            "total_lost_value_inr": float(agg_row["total_lost_value_inr"] or 0.0),
            "trip_features_parquet": str(trip_feat_out),
            "route_commodity_parquet": str(route_comm_out),
        }
        with (processed_dir / "feature_summary.json").open("w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

        logger.info("Phase 4 summary: %s", summary)
        return summary
    finally:
        spark.stop()


if __name__ == "__main__":
    out = run_phase4()
    print("PHASE 4 FEATURE ENGINEERING COMPLETE")
    print(json.dumps(out, indent=2))
