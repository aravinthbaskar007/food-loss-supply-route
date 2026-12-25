"""Phase 7 Risk Score (I1) and Data Confidence (E8) calculations."""

import json
from pathlib import Path

from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType

from src.feature_engineering import load_commodities_config, resolve_commodity_rule_key
from src.logging_utils import get_logger
from src.windows_hadoop import get_project_root

logger = get_logger(__name__, log_file="logs/phase7_risk.log")


def load_risk_config(config_path: Path | None = None) -> dict:
    """Load risk formula weights, limits, and confidence deductions from config."""
    path = config_path or (get_project_root() / "config" / "risk_config.json")
    if not path.is_file():
        raise FileNotFoundError(f"Risk config not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def classify_risk_band(score: float, bands_cfg: dict | None = None) -> str:
    """Map risk score (0-100) to Low / Medium / High / Critical."""
    cfg = bands_cfg or {"low_max_exclusive": 30.0, "medium_max_exclusive": 55.0, "high_max_exclusive": 75.0}
    if score < float(cfg["low_max_exclusive"]):
        return "Low"
    if score < float(cfg["medium_max_exclusive"]):
        return "Medium"
    if score < float(cfg["high_max_exclusive"]):
        return "High"
    return "Critical"


def classify_confidence_band(score: float, bands_cfg: dict | None = None) -> str:
    """Map data confidence score (0-100) to High (80+), Medium (50-79), or Low (<50)."""
    cfg = bands_cfg or {"high_min": 80.0, "medium_min": 50.0}
    if score >= float(cfg["high_min"]):
        return "High"
    if score >= float(cfg["medium_min"]):
        return "Medium"
    return "Low"


def compute_single_trip_risk(
    commodity: str,
    temp_c: float,
    duration_hours: float,
    distance_km: float,
    storage_type: str,
    earlier_avg_loss_pct: float,
    risk_cfg: dict,
    comm_cfg: dict,
    weights_override: dict[str, float] | None = None,
    rule_key_override: str | None = None,
) -> dict:
    """Pure-Python risk score formula shared by unit tests, sensitivity analysis (E7), and What-If simulator (I3)."""
    weights = weights_override or risk_cfg["risk_weights"]
    limits = risk_cfg["normalization_limits"]
    sc_map = risk_cfg["commodity_vulnerability_sC"]
    ss_map = risk_cfg["storage_risk_sS"]

    comm_key = (commodity or "other").strip().lower()
    rule_key = rule_key_override or resolve_commodity_rule_key(
        comm_key, onion_mode=comm_cfg.get("onion_storage_mode_default", "cold_stored")
    )
    comm_rule = comm_cfg["commodities"].get(rule_key, comm_cfg["commodities"]["other"])
    tmin = float(comm_rule["tmin_c"])
    tmax = float(comm_rule["tmax_c"])

    deg_outside = max(0.0, float(temp_c) - tmax, tmin - float(temp_c))
    sT = min(1.0, deg_outside / float(limits["temp_deviation_max_c"]))
    sD = min(1.0, max(0.0, float(duration_hours)) / float(limits["duration_max_hours"]))
    sK = min(1.0, max(0.0, float(distance_km)) / float(limits["distance_max_km"]))
    sC = float(sc_map.get(comm_key, sc_map.get("other", 0.6)))
    sH = min(1.0, max(0.0, float(earlier_avg_loss_pct)) / float(limits["history_loss_max_pct"]))
    stor_key = (storage_type or "open").strip().lower()
    sS = float(ss_map.get(stor_key, 1.0))

    raw_sum = (
        float(weights["sT"]) * sT
        + float(weights["sD"]) * sD
        + float(weights["sK"]) * sK
        + float(weights["sC"]) * sC
        + float(weights["sH"]) * sH
        + float(weights["sS"]) * sS
    )
    risk_score = round(100.0 * raw_sum, 2)
    band = classify_risk_band(risk_score, risk_cfg["risk_bands"])

    reasons = []
    if deg_outside > 0:
        reasons.append(f"Temp outside {tmin}-{tmax} C by {deg_outside:.1f} C (sT={sT:.2f})")
    if float(duration_hours) >= 12.0:
        reasons.append(f"Long transit duration {duration_hours:.1f} h (sD={sD:.2f})")
    if stor_key in ("open", "ventilated"):
        reasons.append(f"Unrefrigerated {stor_key} transport (sS={sS:.2f})")
    if float(earlier_avg_loss_pct) >= 10.0:
        reasons.append(f"High prior route loss avg {earlier_avg_loss_pct:.1f}% (sH={sH:.2f})")
    if sC >= 0.8:
        reasons.append(f"High perishability commodity {comm_key} (sC={sC:.2f})")
    if float(distance_km) >= 400.0:
        reasons.append(f"Long haul distance {distance_km:.0f} km (sK={sK:.2f})")
    if not reasons:
        reasons.append("Within normal temperature, storage, and distance operating thresholds")

    return {
        "risk_score": risk_score,
        "risk_band": band,
        "sT": round(sT, 4),
        "sD": round(sD, 4),
        "sK": round(sK, 4),
        "sC": round(sC, 4),
        "sH": round(sH, 4),
        "sS": round(sS, 4),
        "degrees_outside_range": round(deg_outside, 2),
        "risk_reasons": "; ".join(reasons),
    }


def compute_single_trip_confidence(
    record_type: str,
    has_sensor_log: bool,
    earlier_trip_count: int,
    missing_fields_count: int = 0,
    quality_flag_count: int = 0,
    is_anomaly: bool = False,
    risk_cfg: dict | None = None,
) -> dict:
    """Pure-Python E8 Data Confidence score (NOT a probability) with transparent deductions."""
    cfg = (risk_cfg or load_risk_config())["data_confidence"]
    ded = cfg["deductions"]
    score = float(cfg["base_score"])
    items = []

    d_missing = float(missing_fields_count) * float(ded["missing_price_or_field"])
    if d_missing > 0:
        score -= d_missing
        items.append(f"Missing fields ({missing_fields_count}): -{d_missing:.0f}")

    rec = (record_type or "Synthetic").strip()
    d_rec = 0.0
    if rec == "Synthetic":
        d_rec = float(ded["synthetic_record"])
        items.append(f"Synthetic data: -{d_rec:.0f}")
    elif rec == "Derived":
        d_rec = float(ded["derived_record"])
        items.append(f"Derived data: -{d_rec:.0f}")
    score -= d_rec

    d_sensor = 0.0 if has_sensor_log else float(ded["no_sensor_log"])
    if d_sensor > 0:
        score -= d_sensor
        items.append(f"No sensor log: -{d_sensor:.0f}")

    d_hist = float(ded["fewer_than_5_past_trips"]) if int(earlier_trip_count) < 5 else 0.0
    if d_hist > 0:
        score -= d_hist
        items.append(f"Fewer than 5 past trips ({earlier_trip_count}): -{d_hist:.0f}")

    d_qflags = float(quality_flag_count) * float(ded["per_quality_flag"])
    if d_qflags > 0:
        score -= d_qflags
        items.append(f"Quality flags ({quality_flag_count}): -{d_qflags:.0f}")

    d_anom = float(ded["anomaly_flagged"]) if is_anomaly else 0.0
    if d_anom > 0:
        score -= d_anom
        items.append(f"Anomaly flagged: -{d_anom:.0f}")

    final_score = round(max(0.0, min(100.0, score)), 2)
    band = classify_confidence_band(final_score, cfg["bands"])
    return {
        "confidence_score": final_score,
        "confidence_band": band,
        "deductions_text": "; ".join(items) if items else "None (0 deductions)",
        "is_probability": False,
    }


def score_trips_risk_and_confidence(
    df: DataFrame,
    risk_cfg: dict,
    weights_override: dict[str, float] | None = None,
) -> DataFrame:
    """Compute Risk Score (I1) and Data Confidence (E8) across all Spark trip rows."""
    w = weights_override or risk_cfg["risk_weights"]
    lim = risk_cfg["normalization_limits"]
    sc_map = risk_cfg["commodity_vulnerability_sC"]
    ss_map = risk_cfg["storage_risk_sS"]
    bands = risk_cfg["risk_bands"]

    conf_cfg = risk_cfg["data_confidence"]
    ded = conf_cfg["deductions"]
    conf_bands = conf_cfg["bands"]

    sC_expr = F.lit(float(sc_map.get("other", 0.6))).cast(DoubleType())
    for comm, val in sc_map.items():
        sC_expr = F.when(F.col("Commodity") == comm, F.lit(float(val))).otherwise(sC_expr)

    sS_expr = F.lit(1.0).cast(DoubleType())
    for stor, val in ss_map.items():
        sS_expr = F.when(F.col("Storage_Type") == stor, F.lit(float(val))).otherwise(sS_expr)

    sT_expr = F.least(F.lit(1.0), F.col("Degrees_Outside_Range") / F.lit(float(lim["temp_deviation_max_c"])))
    sD_expr = F.least(F.lit(1.0), F.col("Duration_Hours") / F.lit(float(lim["duration_max_hours"])))
    sK_expr = F.least(F.lit(1.0), F.col("Distance_KM") / F.lit(float(lim["distance_max_km"])))
    sH_expr = F.least(F.lit(1.0), F.col("Earlier_Avg_Loss_Pct") / F.lit(float(lim["history_loss_max_pct"])))

    risk_expr = F.round(
        F.lit(100.0) * (
            F.lit(float(w["sT"])) * sT_expr
            + F.lit(float(w["sD"])) * sD_expr
            + F.lit(float(w["sK"])) * sK_expr
            + F.lit(float(w["sC"])) * sC_expr
            + F.lit(float(w["sH"])) * sH_expr
            + F.lit(float(w["sS"])) * sS_expr
        ),
        2,
    )

    band_expr = (
        F.when(risk_expr < F.lit(float(bands["low_max_exclusive"])), F.lit("Low"))
        .when(risk_expr < F.lit(float(bands["medium_max_exclusive"])), F.lit("Medium"))
        .when(risk_expr < F.lit(float(bands["high_max_exclusive"])), F.lit("High"))
        .otherwise(F.lit("Critical"))
    )

    risk_reasons = F.array_compact(
        F.array(
            F.when(
                F.col("Degrees_Outside_Range") > 0,
                F.concat(F.lit("Temp outside safe range (+"), F.round(F.col("Degrees_Outside_Range"), 1), F.lit(" C)")),
            ),
            F.when(
                F.col("Is_Over_Planned_Duration"),
                F.concat(F.lit("Delayed +"), F.round(F.col("Duration_Overrun_Hours"), 1), F.lit(" h over plan")),
            ),
            F.when(
                F.col("Storage_Type").isin("open", "ventilated"),
                F.concat(F.lit("Unrefrigerated storage ("), F.col("Storage_Type"), F.lit(")")),
            ),
            F.when(
                F.col("Earlier_Avg_Loss_Pct") >= 10.0,
                F.concat(F.lit("High earlier route loss avg ("), F.round(F.col("Earlier_Avg_Loss_Pct"), 1), F.lit("%)")),
            ),
            F.when(sC_expr >= 0.8, F.concat(F.lit("Perishable commodity ("), F.col("Commodity"), F.lit(")"))),
            F.when(F.col("Distance_KM") >= 400.0, F.concat(F.lit("Long haul ("), F.round(F.col("Distance_KM"), 0), F.lit(" km)"))),
        )
    )

    # E8 Data Confidence deductions
    missing_fields_cnt = (
        F.when(F.col("Modal_Price").isNull(), 1).otherwise(0)
        + F.when(F.col("Loss_Source").isNull() | (F.trim(F.col("Loss_Source")) == ""), 1).otherwise(0)
    )
    d_missing = missing_fields_cnt * F.lit(float(ded["missing_price_or_field"]))
    d_rec = (
        F.when(F.col("Record_Type") == "Synthetic", F.lit(float(ded["synthetic_record"])))
        .when(F.col("Record_Type") == "Derived", F.lit(float(ded["derived_record"])))
        .otherwise(F.lit(0.0))
    )
    d_sensor = F.when(~F.col("Has_Sensor_Log"), F.lit(float(ded["no_sensor_log"]))).otherwise(F.lit(0.0))
    d_hist = F.when(F.col("Earlier_Trip_Count") < 5, F.lit(float(ded["fewer_than_5_past_trips"]))).otherwise(F.lit(0.0))
    d_qflags = F.col("Quality_Flag_Count") * F.lit(float(ded["per_quality_flag"]))
    d_anom = F.when(F.col("Is_Anomaly"), F.lit(float(ded["anomaly_flagged"]))).otherwise(F.lit(0.0))

    raw_conf = F.lit(float(conf_cfg["base_score"])) - (d_missing + d_rec + d_sensor + d_hist + d_qflags + d_anom)
    conf_score = F.round(F.greatest(F.lit(0.0), F.least(F.lit(100.0), raw_conf)), 2)
    conf_band = (
        F.when(conf_score >= F.lit(float(conf_bands["high_min"])), F.lit("High"))
        .when(conf_score >= F.lit(float(conf_bands["medium_min"])), F.lit("Medium"))
        .otherwise(F.lit("Low"))
    )

    conf_ded_items = F.array_compact(
        F.array(
            F.when(d_missing > 0, F.concat(F.lit("Missing fields: -"), d_missing.cast("int"))),
            F.when(d_rec > 0, F.concat(F.col("Record_Type"), F.lit(" data: -"), d_rec.cast("int"))),
            F.when(d_sensor > 0, F.concat(F.lit("No sensor log: -"), d_sensor.cast("int"))),
            F.when(d_hist > 0, F.concat(F.lit("Fewer than 5 past trips: -"), d_hist.cast("int"))),
            F.when(d_qflags > 0, F.concat(F.lit("Quality flags: -"), d_qflags.cast("int"))),
            F.when(d_anom > 0, F.concat(F.lit("Anomaly flagged: -"), d_anom.cast("int"))),
        )
    )

    return (
        df
        .withColumn("Risk_sT", F.round(sT_expr, 4))
        .withColumn("Risk_sD", F.round(sD_expr, 4))
        .withColumn("Risk_sK", F.round(sK_expr, 4))
        .withColumn("Risk_sC", F.round(sC_expr, 4))
        .withColumn("Risk_sH", F.round(sH_expr, 4))
        .withColumn("Risk_sS", F.round(sS_expr, 4))
        .withColumn("Risk_Score", risk_expr)
        .withColumn("Risk_Band", band_expr)
        .withColumn(
            "Risk_Reasons",
            F.when(F.size(risk_reasons) > 0, F.concat_ws("; ", risk_reasons))
            .otherwise(F.lit("Operating within normal commodity thresholds")),
        )
        .withColumn("Deduct_Missing_Fields", d_missing)
        .withColumn("Deduct_Record_Type", d_rec)
        .withColumn("Deduct_No_Sensor", d_sensor)
        .withColumn("Deduct_Low_History", d_hist)
        .withColumn("Deduct_Quality_Flags", d_qflags)
        .withColumn("Deduct_Anomaly", d_anom)
        .withColumn("Confidence_Score", conf_score)
        .withColumn("Confidence_Band", conf_band)
        .withColumn(
            "Confidence_Deductions",
            F.when(F.size(conf_ded_items) > 0, F.concat_ws("; ", conf_ded_items))
            .otherwise(F.lit("None (0 deductions)")),
        )
    )


def build_route_risk_summary(scored_df: DataFrame, risk_cfg: dict) -> DataFrame:
    """Aggregate scored trips into route-level profiles (150 routes)."""
    bands = risk_cfg["risk_bands"]
    conf_bands = risk_cfg["data_confidence"]["bands"]

    agg = (
        scored_df
        .groupBy("Route_ID", "Source", "Destination")
        .agg(
            F.count("*").alias("Total_Trips"),
            F.round(F.avg("Distance_KM"), 2).alias("Avg_Distance_KM"),
            F.round(F.avg("Temperature"), 2).alias("Avg_Temperature_C"),
            F.round(F.avg("Duration_Hours"), 2).alias("Avg_Duration_Hours"),
            F.round(F.avg("Planned_Duration_Hours"), 2).alias("Avg_Planned_Duration_Hours"),
            F.round(F.avg("Degree_Hours"), 2).alias("Avg_Degree_Hours"),
            F.round(F.avg("Shelf_Life_Used_Pct"), 2).alias("Avg_Shelf_Life_Used_Pct"),
            F.round(F.avg("Food_Loss_Percentage"), 2).alias("Avg_Loss_Pct"),
            F.round(F.sum("Quantity_KG"), 2).alias("Total_Quantity_KG"),
            F.round(F.sum("Lost_KG"), 2).alias("Total_Lost_KG"),
            F.round(F.sum(F.coalesce(F.col("Lost_Value_INR"), F.lit(0.0))), 2).alias("Total_Lost_Value_INR"),
            F.round(F.avg("Risk_Score"), 2).alias("Avg_Risk_Score"),
            F.round(F.max("Risk_Score"), 2).alias("Max_Risk_Score"),
            F.round(F.avg(F.when(F.col("Risk_Band").isin("High", "Critical"), 1.0).otherwise(0.0)) * 100.0, 2).alias("High_Or_Critical_Pct"),
            F.round(F.avg("Confidence_Score"), 2).alias("Avg_Confidence_Score"),
            F.round(F.avg(F.when(F.col("Is_High_Loss_Cluster"), 1.0).otherwise(0.0)) * 100.0, 2).alias("High_Loss_Cluster_Trip_Pct"),
            F.sum(F.when(F.col("Is_Anomaly"), 1).otherwise(0)).alias("Anomaly_Trip_Count"),
            F.sum(F.when(F.col("Record_Type") == "Actual", 1).otherwise(0)).alias("Actual_Trips"),
            F.sum(F.when(F.col("Record_Type") == "Synthetic", 1).otherwise(0)).alias("Synthetic_Trips"),
        )
    )

    route_band = (
        F.when(F.col("Avg_Risk_Score") < F.lit(float(bands["low_max_exclusive"])), F.lit("Low"))
        .when(F.col("Avg_Risk_Score") < F.lit(float(bands["medium_max_exclusive"])), F.lit("Medium"))
        .when(F.col("Avg_Risk_Score") < F.lit(float(bands["high_max_exclusive"])), F.lit("High"))
        .otherwise(F.lit("Critical"))
    )
    route_conf_band = (
        F.when(F.col("Avg_Confidence_Score") >= F.lit(float(conf_bands["high_min"])), F.lit("High"))
        .when(F.col("Avg_Confidence_Score") >= F.lit(float(conf_bands["medium_min"])), F.lit("Medium"))
        .otherwise(F.lit("Low"))
    )

    return (
        agg
        .withColumn("Route_Risk_Band", route_band)
        .withColumn("Route_Confidence_Band", route_conf_band)
        .orderBy(F.col("Avg_Risk_Score").desc())
    )
