"""Phase 8 Recommendations (I2, I7) and Alerts (I6)."""

import json
from pathlib import Path

import pandas as pd
from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from src.feature_engineering import load_commodities_config
from src.logging_utils import get_logger
from src.risk_and_confidence import compute_single_trip_risk, load_risk_config
from src.spark_session import create_spark_session, load_project_config
from src.windows_hadoop import get_project_root

logger = get_logger(__name__, log_file="logs/phase8_recs_alerts.log")


def generate_alerts(scored_trips_df: DataFrame) -> tuple[DataFrame, dict]:
    """Generate I6 alerts: temperature limit, over planned duration, and high-loss cluster.

    Strictly labels Alert_Mode as 'Real-Time (Actual Sensor)' ONLY when both the trip
    and its matched sensor log are Actual observations; otherwise 'Demonstration (Synthetic/Historical)'.
    """
    alert_temp = F.col("Temp_Exceeds_Limit")
    alert_dur = F.col("Is_Over_Planned_Duration")
    alert_cluster = F.coalesce(F.col("Is_High_Loss_Cluster"), F.lit(False))

    alert_types = F.array_compact(
        F.array(
            F.when(alert_temp, F.lit("Temperature Limit Exceeded")),
            F.when(alert_dur, F.lit("Over Planned Duration")),
            F.when(alert_cluster, F.lit("High-Loss Cluster")),
        )
    )

    is_real_time = (
        (F.col("Record_Type") == "Actual")
        & F.col("Has_Sensor_Log")
        & (F.col("Sensor_Record_Type") == "Actual")
    )
    alert_mode = F.when(is_real_time, F.lit("Real-Time (Actual Live Sensor)")).otherwise(
        F.lit("Demonstration monitoring (Synthetic/Historical)")
    )

    alert_count = F.size(alert_types)
    severity = (
        F.when(alert_count >= 3, F.lit("Critical"))
        .when(alert_count == 2, F.lit("High"))
        .when(alert_count == 1, F.lit("Medium"))
        .otherwise(F.lit("None"))
    )

    alerts_df = (
        scored_trips_df
        .withColumn("Alert_Temp_Limit", alert_temp)
        .withColumn("Alert_Over_Duration", alert_dur)
        .withColumn("Alert_High_Loss_Cluster", alert_cluster)
        .withColumn("Alert_Count", alert_count)
        .withColumn("Alert_Types", F.concat_ws("; ", alert_types))
        .withColumn("Alert_Severity", severity)
        .withColumn("Alert_Mode", alert_mode)
    )

    agg_row = alerts_df.agg(
        F.count("*").alias("total_trips"),
        F.sum(F.when(F.col("Alert_Count") > 0, 1).otherwise(0)).alias("trips_with_alerts"),
        F.sum(F.when(F.col("Alert_Temp_Limit"), 1).otherwise(0)).alias("temp_alerts"),
        F.sum(F.when(F.col("Alert_Over_Duration"), 1).otherwise(0)).alias("duration_alerts"),
        F.sum(F.when(F.col("Alert_High_Loss_Cluster"), 1).otherwise(0)).alias("cluster_alerts"),
        F.sum(F.when(F.col("Alert_Mode") == "Real-Time (Actual Live Sensor)", 1).otherwise(0)).alias("realtime_count"),
        F.sum(F.when(F.col("Alert_Mode") != "Real-Time (Actual Live Sensor)", 1).otherwise(0)).alias("demo_count"),
    ).collect()[0]

    summary = {
        "total_trips": int(agg_row["total_trips"] or 0),
        "trips_with_alerts": int(agg_row["trips_with_alerts"] or 0),
        "temp_limit_alerts": int(agg_row["temp_alerts"] or 0),
        "over_planned_duration_alerts": int(agg_row["duration_alerts"] or 0),
        "high_loss_cluster_alerts": int(agg_row["cluster_alerts"] or 0),
        "realtime_sensor_alerts": int(agg_row["realtime_count"] or 0),
        "demonstration_alerts": int(agg_row["demo_count"] or 0),
        "mode_label_rule": "Real-Time only when Record_Type=Actual AND Has_Sensor_Log=True AND Sensor_Record_Type=Actual.",
    }
    logger.info("Alerts Summary: %s", summary)
    return alerts_df, summary


def _match_fpgrowth_pattern(
    commodity: str,
    dominant_storage: str,
    pct_temp_exceeded: float,
    pct_overrun: float,
    rules_df: pd.DataFrame,
) -> str:
    """Find the strongest matching FP-Growth rule (highest lift) for the route-commodity condition."""
    if rules_df.empty:
        return "No FP-Growth rules available."

    comm_tag = f"commodity={commodity}"
    stor_tag = f"storage={dominant_storage}"

    candidates = rules_df[rules_df["antecedent_str"].str.contains(comm_tag, na=False)].copy()
    if candidates.empty:
        candidates = rules_df.copy()

    def _score_row(ant: str) -> int:
        score = 0
        if comm_tag in ant:
            score += 3
        if stor_tag in ant:
            score += 2
        if pct_temp_exceeded >= 40.0 and "temp=high" in ant:
            score += 2
        if pct_overrun >= 40.0 and ("duration=long" in ant or "duration=delayed" in ant):
            score += 2
        return score

    candidates["_match_score"] = candidates["antecedent_str"].apply(_score_row)
    best = candidates.sort_values(["_match_score", "lift", "confidence"], ascending=[False, False, False]).iloc[0]
    return (
        f"Rule: [{best['antecedent_str']}] -> {best['consequent_str']} "
        f"(support={best['support']:.4f}, confidence={best['confidence']:.4f}, lift={best['lift']:.4f})"
    )


def generate_route_recommendations(
    scored_trips_df: DataFrame,
    rc_clustered_df: DataFrame,
    rules_df: pd.DataFrame,
    risk_cfg: dict,
    comm_cfg: dict,
) -> pd.DataFrame:
    """Generate I2 & I7 explainable recommendations per route-commodity pair.

    Every recommendation explicitly states Problem, Features, Pattern, Reason,
    and Expected_Improvement (simulated risk reduction, never food saved).
    Never calls any route 'optimal' without real alternative-route data.
    """
    rc_risk = (
        scored_trips_df
        .groupBy("Route_ID", "Commodity")
        .agg(
            F.round(F.avg("Risk_Score"), 2).alias("Current_Risk_Score"),
            F.round(F.avg("Confidence_Score"), 2).alias("Avg_Confidence_Score"),
            F.round(F.avg("Earlier_Avg_Loss_Pct"), 2).alias("Mean_Earlier_Loss_Pct"),
            F.round(F.avg(F.coalesce(F.col("Price_Per_KG"), F.lit(0.0))), 2).alias("Avg_Price_Per_KG"),
            F.sum(F.when(F.col("Temp_Exceeds_Limit"), 1).otherwise(0)).alias("Temp_Alert_Count"),
            F.sum(F.when(F.col("Is_Over_Planned_Duration"), 1).otherwise(0)).alias("Duration_Alert_Count"),
        )
    )

    joined_pdf = rc_clustered_df.join(rc_risk, on=["Route_ID", "Commodity"], how="left").toPandas()
    comm_rules = comm_cfg["commodities"]
    rec_rows = []

    for _, row in joined_pdf.iterrows():
        route_id = str(row["Route_ID"])
        src = str(row["Source"])
        dst = str(row["Destination"])
        commodity = str(row["Commodity"])
        rule = comm_rules.get(commodity, comm_rules["other"])

        share_map = {
            "refrigerated": float(row["Share_Refrigerated"]),
            "insulated": float(row["Share_Insulated"]),
            "ventilated": float(row["Share_Ventilated"]),
            "open": float(row["Share_Open"]),
        }
        dom_storage = max(share_map, key=share_map.get)
        avg_temp = float(row["Avg_Temperature_C"])
        avg_deg_out = float(row["Avg_Degrees_Outside_C"])
        avg_dur = float(row["Avg_Duration_Hours"])
        avg_plan = float(row["Avg_Planned_Duration_Hours"])
        avg_overrun = float(row["Avg_Overrun_Hours"])
        avg_dist = float(row["Avg_Distance_KM"])
        avg_loss = float(row["Avg_Loss_Pct"])
        pct_temp_exc = float(row["Pct_Temp_Limit_Exceeded"])
        pct_overrun = float(row["Pct_Over_Planned_Duration"])
        unrefrig_share = (share_map["open"] + share_map["ventilated"]) * 100.0
        cur_risk = float(row["Current_Risk_Score"])
        earlier_loss = float(row["Mean_Earlier_Loss_Pct"])
        is_high_cluster = bool(row["Is_High_Loss_Cluster"])

        # Determine dominant problem & target intervention
        if unrefrig_share >= 40.0 and avg_deg_out >= 3.0:
            intervention_type = "Cold_Chain_Storage_Upgrade"
            problem = (
                f"High thermal exposure in unrefrigerated transport ({unrefrig_share:.0f}% open/ventilated) "
                f"on {src} -> {dst} for {commodity}."
            )
            rec_storage = str(rule["preferred_storage"])
            rec_temp = round((float(rule["tmin_c"]) + float(rule["tmax_c"])) / 2.0, 1)
            rec_dur = avg_plan
        elif avg_deg_out >= 2.0 or pct_temp_exc >= 50.0:
            intervention_type = "Pre_Cooling_And_Temp_Control"
            problem = (
                f"Temperature exceeds safe {commodity} range ({rule['tmin_c']}-{rule['tmax_c']} C) "
                f"on {pct_temp_exc:.0f}% of trips (avg {avg_temp:.1f} C)."
            )
            rec_storage = str(rule["preferred_storage"])
            rec_temp = round((float(rule["tmin_c"]) + float(rule["tmax_c"])) / 2.0, 1)
            rec_dur = avg_dur
        elif avg_overrun >= 1.5 or pct_overrun >= 50.0:
            intervention_type = "Dispatch_And_Transit_Time_Control"
            problem = (
                f"Frequent transit delays averaging +{avg_overrun:.1f} h over planned {avg_plan:.1f} h "
                f"on {src} -> {dst} ({pct_overrun:.0f}% delayed)."
            )
            rec_storage = dom_storage if dom_storage in rule["acceptable_storage"] else str(rule["preferred_storage"])
            rec_temp = avg_temp
            rec_dur = avg_plan
        else:
            intervention_type = "Preventive_Sensor_Monitoring"
            problem = (
                f"Moderate baseline exposure on {route_id} ({src} -> {dst}, {commodity}); "
                f"maintain thermal and schedule discipline."
            )
            rec_storage = str(rule["preferred_storage"])
            rec_temp = round((float(rule["tmin_c"]) + float(rule["tmax_c"])) / 2.0, 1)
            rec_dur = min(avg_dur, avg_plan)

        # Simulate recommended conditions using exact Phase 7 risk formula (never claims food saved)
        sim_res = compute_single_trip_risk(
            commodity=commodity,
            temp_c=rec_temp,
            duration_hours=rec_dur,
            distance_km=avg_dist,
            storage_type=rec_storage,
            earlier_avg_loss_pct=earlier_loss,
            risk_cfg=risk_cfg,
            comm_cfg=comm_cfg,
        )
        rec_risk = float(sim_res["risk_score"])
        risk_delta = round(cur_risk - rec_risk, 2)

        features_str = (
            f"Trips={int(row['Trip_Count'])}, AvgTemp={avg_temp:.1f}C (Safe {rule['tmin_c']}-{rule['tmax_c']}C), "
            f"DegreeHours={float(row['Avg_Degree_Hours']):.1f}, Duration={avg_dur:.1f}h (Plan {avg_plan:.1f}h), "
            f"Open={share_map['open']*100:.0f}% / Vent={share_map['ventilated']*100:.0f}%, "
            f"AvgLoss={avg_loss:.1f}%, Risk={cur_risk:.1f}"
        )
        pattern_str = _match_fpgrowth_pattern(commodity, dom_storage, pct_temp_exc, pct_overrun, rules_df)

        reason_parts = [
            f"{commodity.title()} held outside {rule['tmin_c']}-{rule['tmax_c']} C accelerates respiration and spoilage (Q10={rule['q10']})."
            if avg_deg_out > 0 else f"Current storage ({dom_storage}) leaves cargo vulnerable to ambient swings."
        ]
        if avg_overrun > 1.0:
            reason_parts.append(f"Transit overrun (+{avg_overrun:.1f} h) extends cumulative thermal aging.")
        if is_high_cluster:
            reason_parts.append(f"Assigned to high-loss cluster ({row['Cluster_Name']}).")

        expected_imp = (
            f"Shifting to {rec_storage} storage at ~{rec_temp:.1f} C and target duration {rec_dur:.1f} h "
            f"lowers the simulated Risk Score from {cur_risk:.1f} to {rec_risk:.1f} "
            f"({risk_delta:+.1f} points, band {sim_res['risk_band']}). "
            f"Note: Simulated risk reduction only; NOT a measured food-saved prediction."
        )

        rec_type_label = (
            "Actual" if int(row["Actual_Trip_Count"]) > 0 and int(row["Synthetic_Trip_Count"]) == 0
            else ("Mixed" if int(row["Actual_Trip_Count"]) > 0 else "Synthetic")
        )
        explanation_text = " ".join(reason_parts)
        intervention_action = (
            f"{intervention_type.replace('_', ' ')}: target {rec_storage} storage at ~{rec_temp:.1f} C "
            f"and {rec_dur:.1f} h transit."
        )
        historical_evidence = (
            f"{int(row['Trip_Count'])} {rec_type_label.lower()} trips on {route_id} ({commodity}); "
            f"historical avg loss {avg_loss:.2f}%, total lost {float(row['Total_Lost_KG']):,.1f} kg, "
            f"estimated economic loss Rs. {float(row['Total_Lost_Value_INR']):,.0f}."
        )

        rec_rows.append({
            "Route_ID": route_id,
            "Source": src,
            "Destination": dst,
            "Commodity": commodity,
            "Cluster_ID": int(row["Cluster_ID"]),
            "Cluster_Name": str(row["Cluster_Name"]),
            "Is_High_Loss_Cluster": is_high_cluster,
            "Trip_Count": int(row["Trip_Count"]),
            "Dominant_Storage": dom_storage,
            "Recommended_Storage": rec_storage,
            "Recommended_Temp_C": rec_temp,
            "Recommended_Duration_Hours": round(rec_dur, 2),
            "Intervention_Type": intervention_type,
            "Intervention": intervention_action,
            "Problem": problem,
            "Features": features_str,
            "Pattern": pattern_str,
            "Reason": explanation_text,
            "Explanation": explanation_text,
            "Expected_Improvement": expected_imp,
            "Historical_Evidence": historical_evidence,
            "Current_Risk_Score": cur_risk,
            "Recommended_Risk_Score": rec_risk,
            "Risk_Reduction_Points": risk_delta,
            "Avg_Loss_Pct": avg_loss,
            "Total_Quantity_KG": float(row["Total_Quantity_KG"]),
            "Total_Lost_KG": float(row["Total_Lost_KG"]),
            "Total_Lost_Value_INR": float(row["Total_Lost_Value_INR"]),
            "Avg_Price_Per_KG": float(row["Avg_Price_Per_KG"]),
            "Avg_Confidence_Score": float(row["Avg_Confidence_Score"]),
            "Temp_Alert_Count": int(row["Temp_Alert_Count"]),
            "Duration_Alert_Count": int(row["Duration_Alert_Count"]),
            "Data_Provenance": rec_type_label,
            "Alternative_Route_Note": (
                "No real alternative-route telemetry exists; recommendation applies to operations "
                "on this corridor and does not claim this corridor is route-optimal."
            ),
        })

    rec_pdf = pd.DataFrame(rec_rows).sort_values(
        ["Current_Risk_Score", "Total_Lost_Value_INR"], ascending=[False, False]
    )
    return rec_pdf


def run_phase8() -> dict:
    """Execute Phase 8 alerts and route-commodity recommendations pipeline."""
    root = get_project_root()
    cfg = load_project_config(root / "config" / "project_config.json")
    risk_cfg = load_risk_config(root / "config" / "risk_config.json")
    comm_cfg = load_commodities_config(root / "config" / "commodities_config.json")
    processed_dir = root / cfg["paths"]["processed_data_dir"]

    trips_scored_parquet = processed_dir / "trips_scored.parquet"
    rc_clustered_parquet = processed_dir / "route_commodity_clustered.parquet"
    rules_csv = processed_dir / "fpgrowth_rules.csv"

    for p in (trips_scored_parquet, rc_clustered_parquet):
        if not p.exists():
            raise FileNotFoundError(f"Missing prerequisite {p}. Run Phases 5-7 first.")

    rules_df = pd.read_csv(rules_csv) if rules_csv.is_file() else pd.DataFrame()

    spark = create_spark_session("Phase8RecommendationsAndAlerts")
    try:
        scored_df = spark.read.parquet(str(trips_scored_parquet))
        rc_df = spark.read.parquet(str(rc_clustered_parquet))

        alerts_df, alerts_summary = generate_alerts(scored_df)
        alerts_out = processed_dir / "alerts.parquet"
        alerts_df.write.mode("overwrite").parquet(str(alerts_out))

        with (processed_dir / "alerts_summary.json").open("w", encoding="utf-8") as f:
            json.dump(alerts_summary, f, indent=2)

        recs_pdf = generate_route_recommendations(scored_df, rc_df, rules_df, risk_cfg, comm_cfg)
        recs_csv = processed_dir / "recommendations.csv"
        recs_pdf.to_csv(recs_csv, index=False)

        recs_spark = spark.read.option("header", "true").option("inferSchema", "true").csv(str(recs_csv))
        recs_parquet = processed_dir / "recommendations.parquet"
        recs_spark.write.mode("overwrite").parquet(str(recs_parquet))

        int_counts = recs_pdf["Intervention_Type"].value_counts().to_dict()
        summary = {
            "alerts_summary": alerts_summary,
            "total_recommendations": int(len(recs_pdf)),
            "intervention_type_counts": {str(k): int(v) for k, v in int_counts.items()},
            "avg_risk_reduction_points": round(float(recs_pdf["Risk_Reduction_Points"].mean()), 2),
            "alerts_parquet": str(alerts_out),
            "recommendations_csv": str(recs_csv),
            "recommendations_parquet": str(recs_parquet),
        }
        with (processed_dir / "recommendations_summary.json").open("w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

        logger.info("Phase 8 complete: %d recommendations generated.", len(recs_pdf))
        return summary
    finally:
        spark.stop()


if __name__ == "__main__":
    out = run_phase8()
    print("PHASE 8 RECOMMENDATIONS & ALERTS COMPLETE")
    print(json.dumps(out, indent=2))
