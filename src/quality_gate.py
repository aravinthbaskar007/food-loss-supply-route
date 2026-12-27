"""Phase 3 Quality Gate (E1): validates trip records, quarantines invalid rows with reasons, and tracks actual-to-synthetic ratio."""

from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType

from src.logging_utils import get_logger

logger = get_logger(__name__, log_file="logs/phase3_quality.log")


def apply_quality_gate(df: DataFrame, cfg: dict) -> tuple[DataFrame, DataFrame, dict]:
    """Run all E1 quality checks on ingested trips without dropping silently.

    Checks:
        - Missing critical fields (Trip_ID, Route_ID, Source, Destination, Commodity,
          Distance_KM, Temperature, Duration_Hours, Planned_Duration_Hours,
          Storage_Type, Arrival_Quantity, Quantity_Unit, Food_Loss_Percentage, Date, Season, Record_Type)
        - Duplicate Trip_ID (first occurrence retained; subsequent duplicates quarantined)
        - Impossible temperature outside [min_valid_temp_c, max_valid_temp_c]
        - Negative or non-positive distance / durations
        - Unsupported Quantity_Unit (supported units normalized to Quantity_KG)
        - Invalid Arrival_Quantity (<= 0) or Food_Loss_Percentage (< 0 or > 100)
        - Invalid categorical values (Commodity, Storage_Type, Season, Record_Type)

    Returns:
        Tuple of (clean_df, quarantined_df, quality_summary_dict).
    """
    qa_cfg = cfg["quality_and_anomalies"]
    data_cfg = cfg["data"]

    min_temp = float(qa_cfg.get("min_valid_temp_c", -20.0))
    max_temp = float(qa_cfg.get("max_valid_temp_c", 60.0))
    max_dist = float(qa_cfg.get("max_valid_distance_km", 5000.0))
    max_dur = float(qa_cfg.get("max_valid_duration_hours", 240.0))
    unit_map: dict[str, float] = qa_cfg.get("unit_to_kg", {"kg": 1.0})

    valid_commodities = [c.lower() for c in data_cfg["commodities"]]
    valid_storage = [s.lower() for s in data_cfg["storage_types"]]
    valid_seasons = ["Winter", "Summer", "Monsoon", "Post-monsoon"]
    valid_record_types = data_cfg["record_types"]

    # Normalize string fields safely for checks
    work = (
        df
        .withColumn("_trip_id", F.trim(F.col("Trip_ID")))
        .withColumn("_route_id", F.trim(F.col("Route_ID")))
        .withColumn("_comm_lc", F.lower(F.trim(F.col("Commodity"))))
        .withColumn("_storage_lc", F.lower(F.trim(F.col("Storage_Type"))))
        .withColumn("_unit_lc", F.lower(F.trim(F.col("Quantity_Unit"))))
    )

    # Duplicate Trip_ID detection (deterministic ordering by Date, Route_ID)
    dup_win = Window.partitionBy("_trip_id").orderBy(F.col("Date").asc_nulls_last(), F.col("_route_id").asc_nulls_last())
    work = work.withColumn(
        "_dup_rank",
        F.when(F.col("_trip_id").isNotNull() & (F.col("_trip_id") != ""), F.row_number().over(dup_win)).otherwise(F.lit(1)),
    )

    # Unit multiplier expression
    unit_mult_expr = F.lit(None).cast(DoubleType())
    for unit_name, factor in unit_map.items():
        unit_mult_expr = F.when(F.col("_unit_lc") == unit_name, F.lit(float(factor))).otherwise(unit_mult_expr)

    missing_required = (
        F.col("_trip_id").isNull() | (F.col("_trip_id") == "")
        | F.col("_route_id").isNull() | (F.col("_route_id") == "")
        | F.col("Source").isNull() | (F.trim(F.col("Source")) == "")
        | F.col("Destination").isNull() | (F.trim(F.col("Destination")) == "")
        | F.col("_comm_lc").isNull() | (F.col("_comm_lc") == "")
        | F.col("Distance_KM").isNull()
        | F.col("Temperature").isNull()
        | F.col("Duration_Hours").isNull()
        | F.col("Planned_Duration_Hours").isNull()
        | F.col("_storage_lc").isNull() | (F.col("_storage_lc") == "")
        | F.col("Arrival_Quantity").isNull()
        | F.col("_unit_lc").isNull() | (F.col("_unit_lc") == "")
        | F.col("Food_Loss_Percentage").isNull()
        | F.col("Date").isNull()
        | F.col("Season").isNull()
        | F.col("Record_Type").isNull()
    )

    reasons_array = F.array_compact(
        F.array(
            F.when(missing_required, F.lit("missing_required_value")),
            F.when(F.col("_dup_rank") > 1, F.lit("duplicate_trip_id")),
            F.when(
                F.col("Temperature").isNotNull() & ((F.col("Temperature") < min_temp) | (F.col("Temperature") > max_temp)),
                F.lit("impossible_temperature"),
            ),
            F.when(
                F.col("Distance_KM").isNotNull() & ((F.col("Distance_KM") <= 0.0) | (F.col("Distance_KM") > max_dist)),
                F.lit("invalid_or_negative_distance"),
            ),
            F.when(
                F.col("Duration_Hours").isNotNull() & ((F.col("Duration_Hours") <= 0.0) | (F.col("Duration_Hours") > max_dur)),
                F.lit("invalid_duration_hours"),
            ),
            F.when(
                F.col("Planned_Duration_Hours").isNotNull() & (F.col("Planned_Duration_Hours") <= 0.0),
                F.lit("invalid_planned_duration"),
            ),
            F.when(
                F.col("_unit_lc").isNotNull() & (F.col("_unit_lc") != "") & unit_mult_expr.isNull(),
                F.lit("wrong_quantity_unit"),
            ),
            F.when(
                F.col("Arrival_Quantity").isNotNull() & (F.col("Arrival_Quantity") <= 0.0),
                F.lit("invalid_quantity"),
            ),
            F.when(
                F.col("Food_Loss_Percentage").isNotNull() & ((F.col("Food_Loss_Percentage") < 0.0) | (F.col("Food_Loss_Percentage") > 100.0)),
                F.lit("invalid_loss_percentage"),
            ),
            F.when(
                F.col("_comm_lc").isNotNull() & (F.col("_comm_lc") != "") & (~F.col("_comm_lc").isin(valid_commodities)),
                F.lit("unsupported_commodity"),
            ),
            F.when(
                F.col("_storage_lc").isNotNull() & (F.col("_storage_lc") != "") & (~F.col("_storage_lc").isin(valid_storage)),
                F.lit("unsupported_storage_type"),
            ),
            F.when(
                F.col("Season").isNotNull() & (~F.col("Season").isin(valid_seasons)),
                F.lit("invalid_season"),
            ),
            F.when(
                F.col("Record_Type").isNotNull() & (~F.col("Record_Type").isin(valid_record_types)),
                F.lit("invalid_record_type"),
            ),
        )
    )

    evaluated = (
        work
        .withColumn("_reasons", reasons_array)
        .withColumn("Quarantine_Reason", F.concat_ws("; ", F.col("_reasons")))
        .withColumn("_is_quarantined", F.size(F.col("_reasons")) > 0)
        .withColumn("Quantity_KG", F.round(F.col("Arrival_Quantity") * unit_mult_expr, 3))
    )

    quarantined_df = (
        evaluated
        .filter(F.col("_is_quarantined"))
        .drop("_trip_id", "_route_id", "_comm_lc", "_storage_lc", "_unit_lc", "_dup_rank", "_reasons", "_is_quarantined")
    )

    # Non-fatal quality flags on clean rows (used by Phase 7 data confidence E8)
    non_fatal_flags = F.array_compact(
        F.array(
            F.when(F.col("Modal_Price").isNull() | F.col("Price_Per_KG").isNull(), F.lit("missing_market_price")),
            F.when(~F.col("Has_Sensor_Log"), F.lit("no_sensor_log")),
            F.when(F.col("Loss_Source").isNull() | (F.trim(F.col("Loss_Source")) == ""), F.lit("missing_loss_source")),
        )
    )

    clean_df = (
        evaluated
        .filter(~F.col("_is_quarantined"))
        .withColumn("Commodity", F.col("_comm_lc"))
        .withColumn("Storage_Type", F.col("_storage_lc"))
        .withColumn("Quality_Flags", F.concat_ws("; ", non_fatal_flags))
        .withColumn("Quality_Flag_Count", F.size(non_fatal_flags))
        .drop("_trip_id", "_route_id", "_comm_lc", "_storage_lc", "_unit_lc", "_dup_rank", "_reasons", "_is_quarantined")
    )

    total_input = evaluated.count()
    clean_count = clean_df.count()
    quarantined_count = quarantined_df.count()

    rec_counts_rows = clean_df.groupBy("Record_Type").count().collect()
    rec_counts = {r["Record_Type"]: int(r["count"]) for r in rec_counts_rows}
    actual_count = rec_counts.get("Actual", 0)
    derived_count = rec_counts.get("Derived", 0)
    synthetic_count = rec_counts.get("Synthetic", 0)
    actual_to_synth_ratio = (
        round(actual_count / synthetic_count, 4) if synthetic_count > 0 else (1.0 if actual_count > 0 else 0.0)
    )

    all_rules = [
        "missing_required_value",
        "duplicate_trip_id",
        "impossible_temperature",
        "invalid_or_negative_distance",
        "invalid_duration_hours",
        "invalid_planned_duration",
        "wrong_quantity_unit",
        "invalid_quantity",
        "invalid_loss_percentage",
        "unsupported_commodity",
        "unsupported_storage_type",
        "invalid_season",
        "invalid_record_type",
    ]
    rule_counts = {rule: 0 for rule in all_rules}
    reason_breakdown = {}
    if quarantined_count > 0:
        for r in quarantined_df.groupBy("Quarantine_Reason").count().collect():
            reason_str = str(r["Quarantine_Reason"])
            cnt = int(r["count"])
            reason_breakdown[reason_str] = cnt
            for rule in all_rules:
                if rule in reason_str:
                    rule_counts[rule] += cnt

    summary = {
        "total_input_rows": int(total_input),
        "clean_rows": int(clean_count),
        "quarantined_rows": int(quarantined_count),
        "pass_rate_pct": round((clean_count / total_input) * 100.0, 2) if total_input > 0 else 0.0,
        "record_type_counts": rec_counts,
        "actual_count": actual_count,
        "derived_count": derived_count,
        "synthetic_count": synthetic_count,
        "actual_to_synthetic_ratio": actual_to_synth_ratio,
        "quarantine_reasons": reason_breakdown,
        "rule_counts": rule_counts,
    }
    logger.info("Quality Gate Summary: %s", summary)
    return clean_df, quarantined_df, summary
