"""Phase 3 Anomaly Detection (E11): flags IQR (1.5) and Z-score (> 3) anomalies without deleting rows."""

from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from src.logging_utils import get_logger

logger = get_logger(__name__, log_file="logs/phase3_quality.log")


def _compute_numeric_bounds(df: DataFrame, col_name: str, iqr_mult: float) -> dict[str, float]:
    """Compute Q1, Q3, IQR bounds, mean, and stddev for one numeric column in Spark."""
    quantiles = df.approxQuantile(col_name, [0.25, 0.75], 0.001)
    q1 = float(quantiles[0]) if len(quantiles) == 2 and quantiles[0] is not None else 0.0
    q3 = float(quantiles[1]) if len(quantiles) == 2 and quantiles[1] is not None else 0.0
    iqr = max(0.0, q3 - q1)
    iqr_low = q1 - iqr_mult * iqr
    iqr_high = q3 + iqr_mult * iqr

    stats_row = df.agg(
        F.avg(col_name).alias("mean_val"),
        F.stddev_pop(col_name).alias("std_val"),
    ).collect()[0]
    mean_val = float(stats_row["mean_val"]) if stats_row["mean_val"] is not None else 0.0
    std_val = float(stats_row["std_val"]) if stats_row["std_val"] is not None else 0.0

    return {
        "q1": round(q1, 4),
        "q3": round(q3, 4),
        "iqr": round(iqr, 4),
        "iqr_low": round(iqr_low, 4),
        "iqr_high": round(iqr_high, 4),
        "mean": round(mean_val, 4),
        "stddev": round(std_val, 4),
    }


def detect_anomalies(df: DataFrame, cfg: dict) -> tuple[DataFrame, dict]:
    """Flag temperature spikes, long durations, odd quantity/loss, and inconsistent sensors.

    Uses IQR (1.5) and Z-score (> 3.0). NEVER deletes any rows.

    Returns:
        Tuple of (annotated_df, anomaly_summary_dict).
    """
    qa_cfg = cfg["quality_and_anomalies"]
    iqr_mult = float(qa_cfg.get("iqr_multiplier", 1.5))
    z_thresh = float(qa_cfg.get("zscore_threshold", 3.0))
    sensor_diff_thresh = float(qa_cfg.get("sensor_temp_diff_threshold_c", 5.0))
    sensor_spread_thresh = float(qa_cfg.get("sensor_internal_spread_threshold_c", 10.0))

    # Commodity-aware IQR & Z-score for Temperature so cold-chain crops (e.g., onion 0-2C)
    # are compared against their own commodity distribution rather than ambient crops.
    temp_bounds_by_comm: dict[str, dict[str, float]] = {}
    commodities = [
        r["Commodity"]
        for r in df.select("Commodity").distinct().collect()
        if r["Commodity"] is not None
    ]
    work = df
    temp_iqr_expr = F.lit(False)
    temp_z_expr = F.lit(False)
    z_temp_expr = F.lit(0.0)

    for comm in commodities:
        sub_df = df.filter(F.col("Commodity") == comm)
        b = _compute_numeric_bounds(sub_df, "Temperature", iqr_mult)
        temp_bounds_by_comm[comm] = b
        std_safe = b["stddev"] if b["stddev"] > 1e-9 else 1.0
        z_expr = F.abs((F.col("Temperature") - F.lit(b["mean"])) / F.lit(std_safe))
        z_temp_expr = F.when(F.col("Commodity") == comm, F.round(z_expr, 3)).otherwise(z_temp_expr)
        temp_iqr_expr = F.when(
            F.col("Commodity") == comm,
            (F.col("Temperature") < F.lit(b["iqr_low"])) | (F.col("Temperature") > F.lit(b["iqr_high"])),
        ).otherwise(temp_iqr_expr)
        if b["stddev"] > 1e-9:
            temp_z_expr = F.when(F.col("Commodity") == comm, z_expr > F.lit(z_thresh)).otherwise(temp_z_expr)

    work = (
        work
        .withColumn("ZScore_temp", z_temp_expr)
        .withColumn("_iqr_temp", temp_iqr_expr)
        .withColumn("_z_temp", temp_z_expr)
    )

    monitored_cols = {
        "Duration_Hours": "duration",
        "Quantity_KG": "quantity",
        "Food_Loss_Percentage": "loss",
    }

    bounds: dict[str, object] = {"Temperature_by_Commodity": temp_bounds_by_comm}
    for col_name, short_key in monitored_cols.items():
        b = _compute_numeric_bounds(work, col_name, iqr_mult)
        bounds[col_name] = b
        std_safe = b["stddev"] if b["stddev"] > 1e-9 else 1.0
        z_col = F.abs((F.col(col_name) - F.lit(b["mean"])) / F.lit(std_safe))
        iqr_flag = (F.col(col_name) < F.lit(b["iqr_low"])) | (F.col(col_name) > F.lit(b["iqr_high"]))
        z_flag = (z_col > F.lit(z_thresh)) if b["stddev"] > 1e-9 else F.lit(False)

        work = (
            work
            .withColumn(f"ZScore_{short_key}", F.round(z_col, 3))
            .withColumn(f"_iqr_{short_key}", iqr_flag)
            .withColumn(f"_z_{short_key}", z_flag)
        )

    sensor_mismatch = (
        F.col("Has_Sensor_Log")
        & F.col("Sensor_Mean_Temp_C").isNotNull()
        & (F.abs(F.col("Temperature") - F.col("Sensor_Mean_Temp_C")) > F.lit(sensor_diff_thresh))
    )
    sensor_high_spread = (
        F.col("Has_Sensor_Log")
        & F.col("Sensor_Max_Temp_C").isNotNull()
        & F.col("Sensor_Min_Temp_C").isNotNull()
        & ((F.col("Sensor_Max_Temp_C") - F.col("Sensor_Min_Temp_C")) > F.lit(sensor_spread_thresh))
    )

    work = (
        work
        .withColumn("Anomaly_Temp_Spike", F.col("_iqr_temp") | F.col("_z_temp"))
        .withColumn("Anomaly_Long_Duration", (F.col("Duration_Hours") > F.lit(bounds["Duration_Hours"]["iqr_high"])) | F.col("_z_duration"))
        .withColumn("Anomaly_Odd_Quantity", F.col("_iqr_quantity") | F.col("_z_quantity"))
        .withColumn("Anomaly_Odd_Loss", F.col("_iqr_loss") | F.col("_z_loss"))
        .withColumn("Anomaly_Inconsistent_Sensor", sensor_mismatch | sensor_high_spread)
    )

    reasons = F.array_compact(
        F.array(
            F.when(F.col("Anomaly_Temp_Spike"), F.lit("temp_spike(IQR/Z>3)")),
            F.when(F.col("Anomaly_Long_Duration"), F.lit("long_duration(IQR/Z>3)")),
            F.when(F.col("Anomaly_Odd_Quantity"), F.lit("odd_quantity(IQR/Z>3)")),
            F.when(F.col("Anomaly_Odd_Loss"), F.lit("odd_loss(IQR/Z>3)")),
            F.when(sensor_mismatch, F.lit("sensor_trip_temp_mismatch")),
            F.when(sensor_high_spread, F.lit("sensor_internal_temp_spread")),
        )
    )

    annotated = (
        work
        .withColumn(
            "Is_Anomaly",
            F.col("Anomaly_Temp_Spike")
            | F.col("Anomaly_Long_Duration")
            | F.col("Anomaly_Odd_Quantity")
            | F.col("Anomaly_Odd_Loss")
            | F.col("Anomaly_Inconsistent_Sensor"),
        )
        .withColumn("Anomaly_Reasons", F.concat_ws("; ", reasons))
        .drop(
            "_iqr_temp", "_z_temp",
            "_iqr_duration", "_z_duration",
            "_iqr_quantity", "_z_quantity",
            "_iqr_loss", "_z_loss",
        )
    )

    counts_row = annotated.agg(
        F.count("*").alias("total_rows"),
        F.sum(F.when(F.col("Is_Anomaly"), 1).otherwise(0)).alias("total_anomalies"),
        F.sum(F.when(F.col("Anomaly_Temp_Spike"), 1).otherwise(0)).alias("temp_spikes"),
        F.sum(F.when(F.col("Anomaly_Long_Duration"), 1).otherwise(0)).alias("long_durations"),
        F.sum(F.when(F.col("Anomaly_Odd_Quantity"), 1).otherwise(0)).alias("odd_quantities"),
        F.sum(F.when(F.col("Anomaly_Odd_Loss"), 1).otherwise(0)).alias("odd_losses"),
        F.sum(F.when(F.col("Anomaly_Inconsistent_Sensor"), 1).otherwise(0)).alias("inconsistent_sensors"),
    ).collect()[0]

    summary = {
        "total_rows_checked": int(counts_row["total_rows"] or 0),
        "total_anomalies_flagged": int(counts_row["total_anomalies"] or 0),
        "rows_deleted": 0,
        "iqr_multiplier": iqr_mult,
        "zscore_threshold": z_thresh,
        "counts_by_type": {
            "temp_spikes": int(counts_row["temp_spikes"] or 0),
            "long_durations": int(counts_row["long_durations"] or 0),
            "odd_quantities": int(counts_row["odd_quantities"] or 0),
            "odd_losses": int(counts_row["odd_losses"] or 0),
            "inconsistent_sensors": int(counts_row["inconsistent_sensors"] or 0),
        },
        "thresholds": bounds,
    }
    logger.info("Anomaly Detection Summary (0 rows deleted): %s", summary)
    return annotated, summary
