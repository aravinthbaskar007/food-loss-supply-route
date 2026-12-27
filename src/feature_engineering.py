"""Phase 4 Feature Engineering: commodity profiles, Degree-Hours (E2), Q10 Shelf-Life Used (E3), and historical route stats."""

import json
from pathlib import Path

from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType, StringType

from src.logging_utils import get_logger
from src.windows_hadoop import get_project_root

logger = get_logger(__name__, log_file="logs/phase4_features.log")


def load_commodities_config(config_path: Path | None = None) -> dict:
    """Load commodity rules, Q10, and reference shelf-life config."""
    path = config_path or (get_project_root() / "config" / "commodities_config.json")
    if not path.is_file():
        raise FileNotFoundError(f"Commodities config not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def resolve_commodity_rule_key(commodity: str, storage_type: str | None = None, onion_mode: str = "cold_stored") -> str:
    """Map (commodity, storage_type) to the matching rule key in commodities_config.json."""
    comm = (commodity or "other").strip().lower()
    if comm == "onion" and onion_mode == "ambient":
        return "onion_ambient"
    return comm


def compute_single_trip_thermal_metrics(
    temp_c: float,
    duration_hours: float,
    commodity: str,
    comm_cfg: dict,
    rule_key_override: str | None = None,
) -> dict[str, float]:
    """Pure-Python single-trip calculation of Degree-Hours (E2) and Shelf-Life Used (E3).

    Shared by unit tests and the Phase 9 What-If Simulator so formulas stay identical.
    """
    commodities = comm_cfg["commodities"]
    key = rule_key_override or resolve_commodity_rule_key(
        commodity, onion_mode=comm_cfg.get("onion_storage_mode_default", "cold_stored")
    )
    rule = commodities.get(key, commodities["other"])

    tmin = float(rule["tmin_c"])
    tmax = float(rule["tmax_c"])
    chilling = float(rule["chilling_limit_c"])
    q10 = float(rule["q10"])
    tref = float(rule["tref_c"])
    ref_hours = float(rule["ref_shelf_life_hours"])

    deg_outside = max(0.0, float(temp_c) - tmax, tmin - float(temp_c))
    degree_hours = deg_outside * float(duration_hours)

    is_chilling_risk = float(temp_c) < chilling
    if float(temp_c) >= chilling:
        shelf_life_used_fraction = (float(duration_hours) * (q10 ** ((float(temp_c) - tref) / 10.0))) / ref_hours
        chilling_hours = 0.0
    else:
        shelf_life_used_fraction = 0.0
        chilling_hours = float(duration_hours)

    return {
        "tmin_c": tmin,
        "tmax_c": tmax,
        "chilling_limit_c": chilling,
        "q10": q10,
        "tref_c": tref,
        "ref_shelf_life_hours": ref_hours,
        "degrees_outside_range": round(deg_outside, 4),
        "degree_hours": round(degree_hours, 4),
        "shelf_life_used_fraction": round(shelf_life_used_fraction, 6),
        "shelf_life_used_pct": round(shelf_life_used_fraction * 100.0, 4),
        "chilling_exposure_hours": round(chilling_hours, 4),
        "is_chilling_risk": is_chilling_risk,
        "shelf_life_estimate_incomplete": is_chilling_risk,
        "shelf_life_status": (
            "Estimate incomplete (chilling risk: T < chilling limit)"
            if is_chilling_risk
            else ("Complete (Q10/ref hours are placeholders)" if rule.get("is_placeholder", True) else "Complete")
        ),
        "is_placeholder": bool(rule.get("is_placeholder", True)),
    }


def _attach_commodity_rules(df: DataFrame, comm_cfg: dict) -> DataFrame:
    """Attach configurable Tmin, Tmax, Chilling_Limit, Q10, Tref, and Ref_Shelf_Life_Hours."""
    commodities = comm_cfg["commodities"]
    onion_mode = comm_cfg.get("onion_storage_mode_default", "cold_stored")

    if onion_mode == "ambient":
        rule_key = F.when(F.col("Commodity") == "onion", F.lit("onion_ambient")).otherwise(F.col("Commodity"))
    else:
        rule_key = F.col("Commodity")

    work = df.withColumn("Commodity_Rule_Key", rule_key)

    def _map_num(field_name: str, default_val: float):
        expr = F.lit(default_val).cast(DoubleType())
        for key, rule in commodities.items():
            expr = F.when(F.col("Commodity_Rule_Key") == key, F.lit(float(rule[field_name]))).otherwise(expr)
        return expr

    pref_expr = F.lit(commodities["other"]["preferred_storage"]).cast(StringType())
    for key, rule in commodities.items():
        pref_expr = F.when(F.col("Commodity_Rule_Key") == key, F.lit(str(rule["preferred_storage"]))).otherwise(pref_expr)

    other_rule = commodities["other"]
    return (
        work
        .withColumn("Tmin_C", _map_num("tmin_c", other_rule["tmin_c"]))
        .withColumn("Tmax_C", _map_num("tmax_c", other_rule["tmax_c"]))
        .withColumn("Chilling_Limit_C", _map_num("chilling_limit_c", other_rule["chilling_limit_c"]))
        .withColumn("Q10_Factor", _map_num("q10", other_rule["q10"]))
        .withColumn("Tref_C", _map_num("tref_c", other_rule["tref_c"]))
        .withColumn("Ref_Shelf_Life_Hours", _map_num("ref_shelf_life_hours", other_rule["ref_shelf_life_hours"]))
        .withColumn("Preferred_Storage", pref_expr)
    )


def compute_trip_features(
    trips_df: DataFrame,
    sensors_df: DataFrame | None,
    comm_cfg: dict,
) -> DataFrame:
    """Compute E2 Degree-Hours, E3 Q10 Shelf-Life Used, E4 Lost KG/Value, and non-leaky earlier loss stats."""
    work = _attach_commodity_rules(trips_df, comm_cfg)

    # Trip-level fallback thermal metrics (always available)
    deg_outside_trip = F.greatest(
        F.lit(0.0),
        F.col("Temperature") - F.col("Tmax_C"),
        F.col("Tmin_C") - F.col("Temperature"),
    )
    trip_degree_hours = deg_outside_trip * F.col("Duration_Hours")

    trip_shelf_used_frac = F.when(
        F.col("Temperature") >= F.col("Chilling_Limit_C"),
        (
            F.col("Duration_Hours")
            * F.pow(F.col("Q10_Factor"), (F.col("Temperature") - F.col("Tref_C")) / F.lit(10.0))
        ) / F.col("Ref_Shelf_Life_Hours"),
    ).otherwise(F.lit(0.0))

    trip_chilling_hours = F.when(
        F.col("Temperature") < F.col("Chilling_Limit_C"),
        F.col("Duration_Hours"),
    ).otherwise(F.lit(0.0))

    # Segment-level calculation when Trip_ID sensor logs are available
    if sensors_df is not None and sensors_df.limit(1).count() > 0:
        trip_meta = work.select(
            "Trip_ID", "Duration_Hours", "Tmin_C", "Tmax_C",
            "Chilling_Limit_C", "Q10_Factor", "Tref_C", "Ref_Shelf_Life_Hours",
        )
        trip_sensors = (
            sensors_df
            .filter(F.col("Trip_ID").isNotNull() & (F.trim(F.col("Trip_ID")) != "") & F.col("Temperature_C").isNotNull())
            .join(trip_meta, on="Trip_ID", how="inner")
        )
        cnt_win = Window.partitionBy("Trip_ID")
        seg = (
            trip_sensors
            .withColumn("_seg_cnt", F.count("*").over(cnt_win))
            .withColumn("_seg_hours", F.col("Duration_Hours") / F.col("_seg_cnt"))
            .withColumn(
                "_seg_deg_out",
                F.greatest(
                    F.lit(0.0),
                    F.col("Temperature_C") - F.col("Tmax_C"),
                    F.col("Tmin_C") - F.col("Temperature_C"),
                ),
            )
            .withColumn("_seg_deg_hours", F.col("_seg_deg_out") * F.col("_seg_hours"))
            .withColumn(
                "_seg_shelf_frac",
                F.when(
                    F.col("Temperature_C") >= F.col("Chilling_Limit_C"),
                    (
                        F.col("_seg_hours")
                        * F.pow(F.col("Q10_Factor"), (F.col("Temperature_C") - F.col("Tref_C")) / F.lit(10.0))
                    ) / F.col("Ref_Shelf_Life_Hours"),
                ).otherwise(F.lit(0.0)),
            )
            .withColumn(
                "_seg_chill_hours",
                F.when(F.col("Temperature_C") < F.col("Chilling_Limit_C"), F.col("_seg_hours")).otherwise(F.lit(0.0)),
            )
        )
        sensor_agg = seg.groupBy("Trip_ID").agg(
            F.sum("_seg_deg_hours").alias("_s_deg_hours"),
            F.sum("_seg_shelf_frac").alias("_s_shelf_frac"),
            F.sum("_seg_chill_hours").alias("_s_chill_hours"),
        )
        work = work.join(sensor_agg, on="Trip_ID", how="left")
        has_seg = F.col("_s_deg_hours").isNotNull()
        final_deg_hours = F.when(has_seg, F.col("_s_deg_hours")).otherwise(trip_degree_hours)
        final_shelf_frac = F.when(has_seg, F.col("_s_shelf_frac")).otherwise(trip_shelf_used_frac)
        final_chill_hours = F.when(has_seg, F.col("_s_chill_hours")).otherwise(trip_chilling_hours)
        is_chilling_viol = F.when(has_seg, F.col("_s_chill_hours") > F.lit(0.0)).otherwise(
            F.col("Temperature") < F.col("Chilling_Limit_C")
        )
        method_col = F.when(has_seg, F.lit("Sensor_Segments")).otherwise(F.lit("Trip_Summary_Fallback"))
    else:
        work = (
            work
            .withColumn("_s_deg_hours", F.lit(None).cast(DoubleType()))
            .withColumn("_s_shelf_frac", F.lit(None).cast(DoubleType()))
            .withColumn("_s_chill_hours", F.lit(None).cast(DoubleType()))
        )
        final_deg_hours = trip_degree_hours
        final_shelf_frac = trip_shelf_used_frac
        final_chill_hours = trip_chilling_hours
        is_chilling_viol = F.col("Temperature") < F.col("Chilling_Limit_C")
        method_col = F.lit("Trip_Summary_Fallback")

    # Non-leaky earlier trip loss history on the same (Route_ID, Commodity) strictly preceding current trip
    hist_win = (
        Window
        .partitionBy("Route_ID", "Commodity")
        .orderBy(F.col("Date").asc(), F.col("Trip_ID").asc())
        .rowsBetween(Window.unboundedPreceding, -1)
    )

    overrun_hours = F.greatest(F.lit(0.0), F.col("Duration_Hours") - F.col("Planned_Duration_Hours"))
    lost_kg = F.col("Quantity_KG") * (F.col("Food_Loss_Percentage") / F.lit(100.0))
    load_value_inr = F.when(F.col("Price_Per_KG").isNotNull(), F.col("Quantity_KG") * F.col("Price_Per_KG"))
    lost_value_inr = F.when(F.col("Price_Per_KG").isNotNull(), lost_kg * F.col("Price_Per_KG"))

    featured = (
        work
        .withColumn("Degrees_Outside_Range", F.round(deg_outside_trip, 4))
        .withColumn("Degree_Hours", F.round(final_deg_hours, 4))
        .withColumn("Degree_Hours_Method", method_col)
        .withColumn("Shelf_Life_Used_Fraction", F.round(final_shelf_frac, 6))
        .withColumn("Shelf_Life_Used_Pct", F.round(final_shelf_frac * F.lit(100.0), 4))
        .withColumn("Chilling_Exposure_Hours", F.round(final_chill_hours, 4))
        .withColumn("Duration_Overrun_Hours", F.round(overrun_hours, 3))
        .withColumn("Overrun_Ratio", F.round(F.col("Duration_Hours") / F.col("Planned_Duration_Hours"), 4))
        .withColumn("Is_Over_Planned_Duration", F.col("Duration_Hours") > F.col("Planned_Duration_Hours"))
        .withColumn("Temp_Exceeds_Limit", (F.col("Temperature") > F.col("Tmax_C")) | (F.col("Temperature") < F.col("Tmin_C")))
        .withColumn("Is_Chilling_Violation", is_chilling_viol)
        .withColumn("Shelf_Life_Estimate_Incomplete", is_chilling_viol)
        .withColumn(
            "Shelf_Life_Status",
            F.when(is_chilling_viol, F.lit("Estimate incomplete (chilling risk)"))
            .otherwise(F.lit("Complete (Placeholder constants)")),
        )
        .withColumn("Lost_KG", F.round(lost_kg, 3))
        .withColumn("Load_Value_INR", F.round(load_value_inr, 2))
        .withColumn("Lost_Value_INR", F.round(lost_value_inr, 2))
        .withColumn("Year_Month", F.date_format(F.col("Date"), "yyyy-MM"))
        .withColumn("Earlier_Trip_Count", F.count("Food_Loss_Percentage").over(hist_win))
        .withColumn("Earlier_Avg_Loss_Pct", F.round(F.coalesce(F.avg("Food_Loss_Percentage").over(hist_win), F.lit(0.0)), 4))
        .drop("_s_deg_hours", "_s_shelf_frac", "_s_chill_hours")
    )
    return featured


def build_route_commodity_profiles(trip_features_df: DataFrame) -> DataFrame:
    """Aggregate trip-level features into route-commodity rows for K-Means & route analytics."""
    return (
        trip_features_df
        .groupBy("Route_ID", "Source", "Destination", "Commodity")
        .agg(
            F.count("*").alias("Trip_Count"),
            F.round(F.avg("Distance_KM"), 2).alias("Avg_Distance_KM"),
            F.round(F.avg("Temperature"), 2).alias("Avg_Temperature_C"),
            F.round(F.avg("Degrees_Outside_Range"), 2).alias("Avg_Degrees_Outside_C"),
            F.round(F.avg("Duration_Hours"), 2).alias("Avg_Duration_Hours"),
            F.round(F.avg("Planned_Duration_Hours"), 2).alias("Avg_Planned_Duration_Hours"),
            F.round(F.avg("Duration_Overrun_Hours"), 2).alias("Avg_Overrun_Hours"),
            F.round(F.avg(F.when(F.col("Is_Over_Planned_Duration"), 1.0).otherwise(0.0)) * 100.0, 2).alias("Pct_Over_Planned_Duration"),
            F.round(F.avg(F.when(F.col("Temp_Exceeds_Limit"), 1.0).otherwise(0.0)) * 100.0, 2).alias("Pct_Temp_Limit_Exceeded"),
            F.round(F.avg("Degree_Hours"), 2).alias("Avg_Degree_Hours"),
            F.round(F.avg("Shelf_Life_Used_Pct"), 3).alias("Avg_Shelf_Life_Used_Pct"),
            F.round(F.avg(F.when(F.col("Storage_Type") == "refrigerated", 1.0).otherwise(0.0)), 4).alias("Share_Refrigerated"),
            F.round(F.avg(F.when(F.col("Storage_Type") == "insulated", 1.0).otherwise(0.0)), 4).alias("Share_Insulated"),
            F.round(F.avg(F.when(F.col("Storage_Type") == "ventilated", 1.0).otherwise(0.0)), 4).alias("Share_Ventilated"),
            F.round(F.avg(F.when(F.col("Storage_Type") == "open", 1.0).otherwise(0.0)), 4).alias("Share_Open"),
            F.round(F.avg("Food_Loss_Percentage"), 2).alias("Avg_Loss_Pct"),
            F.round(F.stddev_pop("Food_Loss_Percentage"), 2).alias("Std_Loss_Pct"),
            F.round(F.sum("Quantity_KG"), 2).alias("Total_Quantity_KG"),
            F.round(F.sum("Lost_KG"), 2).alias("Total_Lost_KG"),
            F.round(F.sum(F.coalesce(F.col("Lost_Value_INR"), F.lit(0.0))), 2).alias("Total_Lost_Value_INR"),
            F.round(F.avg(F.when(F.col("Has_Sensor_Log"), 1.0).otherwise(0.0)) * 100.0, 2).alias("Sensor_Coverage_Pct"),
            F.sum(F.when(F.col("Record_Type") == "Actual", 1).otherwise(0)).alias("Actual_Trip_Count"),
            F.sum(F.when(F.col("Record_Type") == "Derived", 1).otherwise(0)).alias("Derived_Trip_Count"),
            F.sum(F.when(F.col("Record_Type") == "Synthetic", 1).otherwise(0)).alias("Synthetic_Trip_Count"),
            F.first("Storage_Type").alias("Sample_Storage_Type"),
        )
    )
