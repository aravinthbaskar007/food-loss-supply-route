"""Phase 3 runner: Quality Gate + Anomaly Detection on ingested Parquet trips."""

import json

from src.anomaly_detector import detect_anomalies
from src.logging_utils import get_logger
from src.quality_gate import apply_quality_gate
from src.spark_session import create_spark_session, load_project_config
from src.windows_hadoop import get_project_root

logger = get_logger("phase3_runner", log_file="logs/phase3_quality.log")


def run_phase3() -> dict:
    """Load ingested_trips.parquet, run quality gate and anomaly flagging, and save outputs."""
    root = get_project_root()
    cfg = load_project_config(root / "config" / "project_config.json")
    processed_dir = root / cfg["paths"]["processed_data_dir"]
    quarantine_dir = root / cfg["paths"]["quarantine_dir"]
    quarantine_dir.mkdir(parents=True, exist_ok=True)

    in_parquet = processed_dir / "ingested_trips.parquet"
    if not in_parquet.exists():
        raise FileNotFoundError(f"Missing Phase 2 output: {in_parquet}. Run Phase 2 first.")

    spark = create_spark_session("Phase3QualityAndAnomalies")
    try:
        raw_df = spark.read.parquet(str(in_parquet))
        clean_df, quarantined_df, quality_summary = apply_quality_gate(raw_df, cfg)

        q_parquet = quarantine_dir / "quarantined_trips.parquet"
        q_csv = quarantine_dir / "quarantined_trips.csv"
        quarantined_df.write.mode("overwrite").parquet(str(q_parquet))
        quarantined_df.toPandas().to_csv(q_csv, index=False)

        annotated_df, anomaly_summary = detect_anomalies(clean_df, cfg)
        cleaned_parquet = processed_dir / "cleaned_trips.parquet"
        annotated_df.write.mode("overwrite").parquet(str(cleaned_parquet))

        anomalies_parquet = processed_dir / "anomalous_trips.parquet"
        annotated_df.filter("Is_Anomaly = true").write.mode("overwrite").parquet(str(anomalies_parquet))

        with (processed_dir / "quality_summary.json").open("w", encoding="utf-8") as f:
            json.dump(quality_summary, f, indent=2)
        with (processed_dir / "anomaly_summary.json").open("w", encoding="utf-8") as f:
            json.dump(anomaly_summary, f, indent=2)

        result = {
            "quality_summary": quality_summary,
            "anomaly_summary": anomaly_summary,
            "cleaned_parquet": str(cleaned_parquet),
            "quarantined_parquet": str(q_parquet),
        }
        logger.info("Phase 3 completed successfully.")
        return result
    finally:
        spark.stop()


if __name__ == "__main__":
    out = run_phase3()
    print("PHASE 3 QUALITY & ANOMALIES COMPLETE")
    print("Quality Summary:", json.dumps(out["quality_summary"], indent=2))
    print("Anomaly Summary:", json.dumps(out["anomaly_summary"], indent=2))
