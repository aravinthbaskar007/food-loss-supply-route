"""Phase 9 Analytics: What-If Simulator (I3, E9), Priority Ranking (E5), Intervention Tracker (E6),
Sensitivity (E7), 90-Day Monitoring (E10), Aggregations (I5, E4), and Route Intelligence (E12).
"""

import json
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from src.feature_engineering import compute_single_trip_thermal_metrics, load_commodities_config
from src.logging_utils import get_logger
from src.risk_and_confidence import classify_risk_band, compute_single_trip_risk, load_risk_config
from src.spark_session import create_spark_session, load_project_config
from src.windows_hadoop import get_project_root

logger = get_logger(__name__, log_file="logs/phase9_analytics.log")

INTERVENTION_COLUMNS = [
    "Intervention_ID",
    "Route_ID",
    "Commodity",
    "Season",
    "Intervention_Type",
    "Intervention_Date",
    "Description",
    "Record_Scope",
    "Trips_Before",
    "Trips_After",
    "Avg_Loss_Before_Pct",
    "Avg_Loss_After_Pct",
    "Loss_Change_Pct",
    "Alerts_Before",
    "Alerts_After",
    "Alert_Change",
    "Causation_Note",
]


def simulate_what_if(
    commodity: str,
    existing_temp_c: float,
    existing_duration_hours: float,
    existing_distance_km: float,
    existing_storage: str,
    sim_temp_c: float,
    sim_duration_hours: float,
    sim_distance_km: float,
    sim_storage: str,
    earlier_avg_loss_pct: float = 15.0,
    sim_commodity: str | None = None,
    historical_avg_loss_pct: float | None = None,
    historical_lost_kg: float | None = None,
    historical_lost_value_inr: float | None = None,
    onion_mode: str = "cold_stored",
) -> dict:
    """I3 & E9: Compare Existing vs Simulated/Recommended conditions without claiming food saved."""
    risk_cfg = load_risk_config()
    comm_cfg = load_commodities_config()

    existing_rule = "onion_ambient" if (commodity == "onion" and onion_mode == "ambient") else None
    sim_comm = sim_commodity or commodity
    sim_rule = "onion_ambient" if (sim_comm == "onion" and onion_mode == "ambient") else None

    ex_risk = compute_single_trip_risk(
        commodity=commodity,
        temp_c=existing_temp_c,
        duration_hours=existing_duration_hours,
        distance_km=existing_distance_km,
        storage_type=existing_storage,
        earlier_avg_loss_pct=earlier_avg_loss_pct,
        risk_cfg=risk_cfg,
        comm_cfg=comm_cfg,
        rule_key_override=existing_rule,
    )
    sim_risk = compute_single_trip_risk(
        commodity=sim_comm,
        temp_c=sim_temp_c,
        duration_hours=sim_duration_hours,
        distance_km=sim_distance_km,
        storage_type=sim_storage,
        earlier_avg_loss_pct=earlier_avg_loss_pct,
        risk_cfg=risk_cfg,
        comm_cfg=comm_cfg,
        rule_key_override=sim_rule,
    )

    ex_therm = compute_single_trip_thermal_metrics(
        existing_temp_c, existing_duration_hours, commodity, comm_cfg, rule_key_override=existing_rule
    )
    sim_therm = compute_single_trip_thermal_metrics(
        sim_temp_c, sim_duration_hours, sim_comm, comm_cfg, rule_key_override=sim_rule
    )

    diff = round(ex_risk["risk_score"] - sim_risk["risk_score"], 2)
    return {
        "status_label": "Simulated (What-If Comparison)",
        "existing": {**ex_risk, **ex_therm, "storage_type": existing_storage, "commodity": commodity},
        "simulated": {**sim_risk, **sim_therm, "storage_type": sim_storage, "commodity": sim_comm},
        "risk_score_difference": diff,
        "degree_hours_difference": round(ex_therm["degree_hours"] - sim_therm["degree_hours"], 2),
        "shelf_life_used_pct_difference": round(
            ex_therm["shelf_life_used_pct"] - sim_therm["shelf_life_used_pct"], 3
        ),
        "historical_existing_impact": {
            "avg_loss_pct": historical_avg_loss_pct,
            "total_lost_kg": historical_lost_kg,
            "total_lost_value_inr": historical_lost_value_inr,
        },
        "comparison_disclaimer": (
            "Simulated risk score reduction reflects input parameter changes only. "
            "Never interpret risk reduction as predicted or guaranteed food saved."
        ),
    }


def simulate_what_if_three_way(
    commodity: str,
    existing_temp_c: float,
    existing_duration_hours: float,
    existing_distance_km: float,
    existing_storage: str,
    sim_temp_c: float,
    sim_duration_hours: float,
    sim_distance_km: float,
    sim_storage: str,
    rec_temp_c: float,
    rec_duration_hours: float,
    rec_distance_km: float,
    rec_storage: str,
    earlier_avg_loss_pct: float = 15.0,
    sim_commodity: str | None = None,
    rec_commodity: str | None = None,
    historical_avg_loss_pct: float | None = None,
    historical_lost_kg: float | None = None,
    historical_lost_value_inr: float | None = None,
    onion_mode: str = "cold_stored",
) -> dict:
    """I3 & E9: Compare Existing, User-Simulated, and Recommended conditions in plain Python."""
    sim_cmp = simulate_what_if(
        commodity=commodity,
        existing_temp_c=existing_temp_c,
        existing_duration_hours=existing_duration_hours,
        existing_distance_km=existing_distance_km,
        existing_storage=existing_storage,
        sim_temp_c=sim_temp_c,
        sim_duration_hours=sim_duration_hours,
        sim_distance_km=sim_distance_km,
        sim_storage=sim_storage,
        earlier_avg_loss_pct=earlier_avg_loss_pct,
        sim_commodity=sim_commodity,
        historical_avg_loss_pct=historical_avg_loss_pct,
        historical_lost_kg=historical_lost_kg,
        historical_lost_value_inr=historical_lost_value_inr,
        onion_mode=onion_mode,
    )
    rec_cmp = simulate_what_if(
        commodity=commodity,
        existing_temp_c=existing_temp_c,
        existing_duration_hours=existing_duration_hours,
        existing_distance_km=existing_distance_km,
        existing_storage=existing_storage,
        sim_temp_c=rec_temp_c,
        sim_duration_hours=rec_duration_hours,
        sim_distance_km=rec_distance_km,
        sim_storage=rec_storage,
        earlier_avg_loss_pct=earlier_avg_loss_pct,
        sim_commodity=rec_commodity or commodity,
        historical_avg_loss_pct=historical_avg_loss_pct,
        historical_lost_kg=historical_lost_kg,
        historical_lost_value_inr=historical_lost_value_inr,
        onion_mode=onion_mode,
    )
    return {
        **sim_cmp,
        "recommended": rec_cmp["simulated"],
        "rec_risk_score_difference": rec_cmp["risk_score_difference"],
        "rec_degree_hours_difference": rec_cmp["degree_hours_difference"],
        "rec_shelf_life_used_pct_difference": rec_cmp["shelf_life_used_pct_difference"],
    }


def compute_priority_and_budget_selection(
    recs_df: pd.DataFrame,
    budget_inr: float,
    cost_map: dict[str, float] | None = None,
) -> tuple[pd.DataFrame, dict]:
    """E5: Priority index = (risk / 100) * quantity_kg * price_per_kg; greedy selection by index per rupee.

    Explicitly NOT a predicted saving.
    """
    risk_cfg = load_risk_config()
    costs = cost_map or risk_cfg.get("intervention_costs_inr", {})
    df = recs_df.copy()

    df["Intervention_Cost_INR"] = df["Intervention_Type"].map(costs).fillna(50000.0).astype(float)
    df["Priority_Index"] = (
        (df["Current_Risk_Score"].astype(float) / 100.0)
        * df["Total_Quantity_KG"].astype(float)
        * df["Avg_Price_Per_KG"].astype(float)
    ).round(2)
    df["Index_Per_Rupee"] = np.where(
        df["Intervention_Cost_INR"] > 0,
        (df["Priority_Index"] / df["Intervention_Cost_INR"]).round(4),
        0.0,
    )
    df["Priority_Note"] = "Exposure-weighted priority index; NOT a predicted saving."

    ranked = df.sort_values(["Index_Per_Rupee", "Priority_Index"], ascending=[False, False]).reset_index(drop=True)
    ranked["Priority_Rank"] = ranked.index + 1

    remaining = float(budget_inr)
    selected_flags = []
    spent = 0.0
    for _, row in ranked.iterrows():
        cost = float(row["Intervention_Cost_INR"])
        if cost <= remaining and cost > 0:
            selected_flags.append(True)
            remaining -= cost
            spent += cost
        else:
            selected_flags.append(False)

    ranked["Selected_In_Budget"] = selected_flags
    summary = {
        "budget_inr": round(float(budget_inr), 2),
        "allocated_inr": round(spent, 2),
        "remaining_inr": round(remaining, 2),
        "selected_count": int(sum(selected_flags)),
        "total_candidates": int(len(ranked)),
        "total_selected_priority_index": round(float(ranked.loc[ranked["Selected_In_Budget"], "Priority_Index"].sum()), 2),
        "disclaimer": "Priority Index ranks economic exposure; it is NOT a predicted financial or food saving.",
    }
    return ranked, summary


def ensure_intervention_tracker(tracker_csv: Path) -> pd.DataFrame:
    """Load or initialize the E6 intervention tracker CSV."""
    tracker_csv.parent.mkdir(parents=True, exist_ok=True)
    if tracker_csv.is_file():
        return pd.read_csv(tracker_csv)
    empty_df = pd.DataFrame(columns=INTERVENTION_COLUMNS)
    empty_df.to_csv(tracker_csv, index=False)
    return empty_df


def record_and_evaluate_intervention(
    trips_df: pd.DataFrame,
    tracker_csv: Path,
    route_id: str,
    commodity: str,
    season: str,
    intervention_type: str,
    intervention_date: str,
    description: str,
    record_scope: str = "Operator_Entry",
) -> tuple[pd.DataFrame, dict]:
    """E6: Save an intervention to CSV and compute before/after loss & alerts for the same commodity & season.

    Claims NO causation.
    """
    existing = ensure_intervention_tracker(tracker_csv)
    int_dt = pd.to_datetime(intervention_date).date()

    work = trips_df.copy()
    work["_date"] = pd.to_datetime(work["Date"]).dt.date
    sub = work[
        (work["Route_ID"] == route_id)
        & (work["Commodity"].str.lower() == commodity.strip().lower())
        & (work["Season"].str.lower() == season.strip().lower())
    ]

    before = sub[sub["_date"] < int_dt]
    after = sub[sub["_date"] >= int_dt]

    trips_before = int(len(before))
    trips_after = int(len(after))
    loss_before = round(float(before["Food_Loss_Percentage"].mean()), 2) if trips_before > 0 else None
    loss_after = round(float(after["Food_Loss_Percentage"].mean()), 2) if trips_after > 0 else None
    loss_change = (
        round(loss_after - loss_before, 2)
        if (loss_before is not None and loss_after is not None)
        else None
    )

    alerts_before = int(before["Alert_Count"].sum()) if (trips_before > 0 and "Alert_Count" in before.columns) else 0
    alerts_after = int(after["Alert_Count"].sum()) if (trips_after > 0 and "Alert_Count" in after.columns) else 0
    alert_change = (alerts_after - alerts_before) if (trips_before > 0 and trips_after > 0) else None

    new_id = f"INT_{len(existing) + 1:04d}"
    entry = {
        "Intervention_ID": new_id,
        "Route_ID": route_id,
        "Commodity": commodity.strip().lower(),
        "Season": season,
        "Intervention_Type": intervention_type,
        "Intervention_Date": str(int_dt),
        "Description": description,
        "Record_Scope": record_scope,
        "Trips_Before": trips_before,
        "Trips_After": trips_after,
        "Avg_Loss_Before_Pct": loss_before,
        "Avg_Loss_After_Pct": loss_after,
        "Loss_Change_Pct": loss_change,
        "Alerts_Before": alerts_before,
        "Alerts_After": alerts_after,
        "Alert_Change": alert_change,
        "Causation_Note": "Observational before/after comparison on same commodity and season; claims NO causation.",
    }
    new_row_df = pd.DataFrame([entry], columns=INTERVENTION_COLUMNS)
    updated = new_row_df if existing.empty else pd.concat([existing, new_row_df], ignore_index=True)
    updated.to_csv(tracker_csv, index=False)
    logger.info("Recorded intervention %s for %s (%s, %s)", new_id, route_id, commodity, season)
    return updated, entry


def run_weight_sensitivity_analysis(trips_pdf: pd.DataFrame, risk_cfg: dict) -> pd.DataFrame:
    """E7: Vary each risk weight (sT, sD, sK, sC, sH, sS) by +/-20% and measure risk & band shifts."""
    base_w = risk_cfg["risk_weights"]
    bands = risk_cfg["risk_bands"]

    sT = trips_pdf["Risk_sT"].to_numpy(dtype=float)
    sD = trips_pdf["Risk_sD"].to_numpy(dtype=float)
    sK = trips_pdf["Risk_sK"].to_numpy(dtype=float)
    sC = trips_pdf["Risk_sC"].to_numpy(dtype=float)
    sH = trips_pdf["Risk_sH"].to_numpy(dtype=float)
    sS = trips_pdf["Risk_sS"].to_numpy(dtype=float)
    base_scores = trips_pdf["Risk_Score"].to_numpy(dtype=float)
    base_bands = trips_pdf["Risk_Band"].to_numpy()

    comp_map = {"sT": sT, "sD": sD, "sK": sK, "sC": sC, "sH": sH, "sS": sS}
    rows = []

    for w_name, base_val in base_w.items():
        for pct_delta, label in [(-0.20, "-20%"), (0.20, "+20%")]:
            mod_w = {k: float(v) for k, v in base_w.items()}
            mod_w[w_name] = float(base_val) * (1.0 + pct_delta)
            w_sum = sum(mod_w.values())
            norm_w = {k: v / w_sum for k, v in mod_w.items()}
            new_scores = 100.0 * sum(norm_w[k] * comp_map[k] for k in comp_map)
            new_bands = np.array([classify_risk_band(float(s), bands) for s in new_scores])

            diff = new_scores - base_scores
            band_change_pct = float((new_bands != base_bands).mean() * 100.0)
            rows.append({
                "Weight_Component": w_name,
                "Base_Weight": float(base_val),
                "Perturbation": label,
                "Raw_Perturbed_Weight": round(mod_w[w_name], 4),
                "Tested_Weight": round(norm_w[w_name], 4),
                "Weight_Sum": round(sum(norm_w.values()), 6),
                "Mean_Risk_Change": round(float(diff.mean()), 3),
                "Mean_Abs_Risk_Change": round(float(np.abs(diff).mean()), 3),
                "Max_Abs_Risk_Change": round(float(np.abs(diff).max()), 3),
                "Trips_Changing_Band_Pct": round(band_change_pct, 2),
            })

    return pd.DataFrame(rows)


def compute_90day_monitoring(trips_pdf: pd.DataFrame, tracker_df: pd.DataFrame) -> pd.DataFrame:
    """E10: Compare last 90 days vs previous 90 days per route.

    Risk change +5 or more = Worsening, -5 or more down = Improving, else Stable.
    """
    df = trips_pdf.copy()
    df["_date"] = pd.to_datetime(df["Date"])
    max_date = df["_date"].max()

    cur_start = max_date - timedelta(days=89)
    prev_end = cur_start - timedelta(days=1)
    prev_start = prev_end - timedelta(days=89)

    cur_df = df[(df["_date"] >= cur_start) & (df["_date"] <= max_date)]
    prev_df = df[(df["_date"] >= prev_start) & (df["_date"] <= prev_end)]

    def _agg(sub: pd.DataFrame, suffix: str) -> pd.DataFrame:
        if sub.empty:
            return pd.DataFrame(columns=[
                "Route_ID", f"Trips_{suffix}", f"Risk_{suffix}", f"Temp_{suffix}",
                f"Duration_{suffix}", f"Loss_{suffix}",
            ])
        return (
            sub.groupby("Route_ID", as_index=False)
            .agg(
                **{
                    f"Trips_{suffix}": ("Trip_ID", "count"),
                    f"Risk_{suffix}": ("Risk_Score", "mean"),
                    f"Temp_{suffix}": ("Temperature", "mean"),
                    f"Duration_{suffix}": ("Duration_Hours", "mean"),
                    f"Loss_{suffix}": ("Food_Loss_Percentage", "mean"),
                }
            )
        )

    routes_meta = df[["Route_ID", "Source", "Destination"]].drop_duplicates("Route_ID")
    g_cur = _agg(cur_df, "Last90")
    g_prev = _agg(prev_df, "Prev90")

    merged = routes_meta.merge(g_cur, on="Route_ID", how="left").merge(g_prev, on="Route_ID", how="left")

    int_counts = (
        tracker_df.groupby("Route_ID").size().reset_index(name="Logged_Interventions")
        if not tracker_df.empty
        else pd.DataFrame(columns=["Route_ID", "Logged_Interventions"])
    )
    merged = merged.merge(int_counts, on="Route_ID", how="left")
    merged["Logged_Interventions"] = pd.to_numeric(merged["Logged_Interventions"], errors="coerce").fillna(0).astype(int)

    for col in [c for c in merged.columns if c.startswith(("Risk_", "Temp_", "Duration_", "Loss_"))]:
        merged[col] = merged[col].round(2)
    for col in ["Trips_Last90", "Trips_Prev90"]:
        merged[col] = merged[col].fillna(0).astype(int)

    merged["Risk_Change_90d"] = (merged["Risk_Last90"] - merged["Risk_Prev90"]).round(2)
    merged["Loss_Change_90d"] = (merged["Loss_Last90"] - merged["Loss_Prev90"]).round(2)
    merged["Temp_Change_90d"] = (merged["Temp_Last90"] - merged["Temp_Prev90"]).round(2)
    merged["Duration_Change_90d"] = (merged["Duration_Last90"] - merged["Duration_Prev90"]).round(2)

    def _status(row: pd.Series) -> str:
        if row["Trips_Last90"] == 0 or row["Trips_Prev90"] == 0 or pd.isna(row["Risk_Change_90d"]):
            return "Insufficient data"
        if row["Risk_Change_90d"] >= 5.0:
            return "Worsening"
        if row["Risk_Change_90d"] <= -5.0:
            return "Improving"
        return "Stable"

    merged["Monitoring_Status"] = merged.apply(_status, axis=1)
    merged["Window_Last90"] = f"{cur_start.date()} to {max_date.date()}"
    merged["Window_Prev90"] = f"{prev_start.date()} to {prev_end.date()}"
    return merged.sort_values(["Risk_Change_90d", "Risk_Last90"], ascending=[False, False])


def build_dashboard_aggregates(trips_pdf: pd.DataFrame, processed_dir: Path) -> dict:
    """I5 & E4: Pre-compute loss & economic tables from actual/pipeline data for fast dashboard loads."""
    df = trips_pdf.copy()
    df["Lost_Value_INR"] = df["Lost_Value_INR"].fillna(0.0)

    def _group_stats(cols: list[str]) -> pd.DataFrame:
        return (
            df.groupby(cols, as_index=False)
            .agg(
                Trip_Count=("Trip_ID", "count"),
                Avg_Loss_Pct=("Food_Loss_Percentage", "mean"),
                Avg_Risk_Score=("Risk_Score", "mean"),
                Avg_Temp_C=("Temperature", "mean"),
                Avg_Degree_Hours=("Degree_Hours", "mean"),
                Avg_Shelf_Life_Used_Pct=("Shelf_Life_Used_Pct", "mean"),
                Total_Quantity_KG=("Quantity_KG", "sum"),
                Total_Lost_KG=("Lost_KG", "sum"),
                Total_Lost_Value_INR=("Lost_Value_INR", "sum"),
            )
            .round(2)
        )

    by_month = _group_stats(["Year_Month"]).sort_values("Year_Month")
    by_season = _group_stats(["Season"]).sort_values("Avg_Loss_Pct", ascending=False)
    by_commodity = _group_stats(["Commodity"]).sort_values("Total_Lost_Value_INR", ascending=False)
    by_route = _group_stats(["Route_ID", "Source", "Destination"]).sort_values("Total_Lost_Value_INR", ascending=False)
    by_cluster = _group_stats(["Cluster_ID", "Cluster_Name", "Is_High_Loss_Cluster"]).sort_values(
        "Avg_Loss_Pct", ascending=False
    )

    by_month.to_csv(processed_dir / "loss_by_month.csv", index=False)
    by_season.to_csv(processed_dir / "loss_by_season.csv", index=False)
    by_commodity.to_csv(processed_dir / "loss_by_commodity.csv", index=False)
    by_route.to_csv(processed_dir / "loss_by_route.csv", index=False)
    by_cluster.to_csv(processed_dir / "loss_by_cluster.csv", index=False)

    return {
        "months": len(by_month),
        "seasons": len(by_season),
        "commodities": len(by_commodity),
        "routes": len(by_route),
        "clusters": len(by_cluster),
    }


def get_route_intelligence(
    route_id: str,
    project_root: Path | None = None,
    preloaded_data: dict | None = None,
) -> dict:
    """E12: Return every saved analytical result for a single Route_ID without rerunning Spark."""
    root = project_root or get_project_root()
    processed_dir = root / "data" / "processed"
    tracker_csv = root / "data" / "interventions" / "intervention_tracker.csv"

    if preloaded_data is not None:
        route_profiles = preloaded_data.get("route_profiles", pd.DataFrame())
        trips_df = preloaded_data.get("trips", pd.DataFrame())
        rc_df = preloaded_data.get("rc_clustered", pd.DataFrame())
        recs_df = preloaded_data.get("recommendations", pd.DataFrame())
        mon_df = preloaded_data.get("monitoring_90d", pd.DataFrame())
        tracker_df = pd.read_csv(tracker_csv) if tracker_csv.is_file() else preloaded_data.get("tracker", pd.DataFrame(columns=INTERVENTION_COLUMNS))
        rules_df = preloaded_data.get("fpg_rules", pd.DataFrame())
        comm_cfg = preloaded_data.get("commodities_cfg") or load_commodities_config()
    else:
        route_profiles = pd.read_csv(processed_dir / "route_profiles.csv")
        trips_df = pd.read_csv(processed_dir / "trips_scored_alerts.csv")
        rc_df = pd.read_csv(processed_dir / "route_commodity_clustered.csv")
        recs_df = pd.read_csv(processed_dir / "recommendations.csv")
        mon_df = pd.read_csv(processed_dir / "route_monitoring_90d.csv")
        tracker_df = pd.read_csv(tracker_csv) if tracker_csv.is_file() else pd.DataFrame(columns=INTERVENTION_COLUMNS)
        rules_df = pd.read_csv(processed_dir / "fpgrowth_rules.csv")
        comm_cfg = load_commodities_config()

    profile_row = route_profiles[route_profiles["Route_ID"] == route_id] if not route_profiles.empty else pd.DataFrame()
    if profile_row.empty:
        raise ValueError(f"Route_ID '{route_id}' not found in route_profiles.csv.")

    route_trips = trips_df[trips_df["Route_ID"] == route_id].sort_values("Date", ascending=False) if not trips_df.empty else pd.DataFrame()
    route_clusters = rc_df[rc_df["Route_ID"] == route_id] if not rc_df.empty else pd.DataFrame()
    route_recs = recs_df[recs_df["Route_ID"] == route_id] if not recs_df.empty else pd.DataFrame()
    route_mon = mon_df[mon_df["Route_ID"] == route_id] if not mon_df.empty else pd.DataFrame()
    route_ints = tracker_df[tracker_df["Route_ID"] == route_id] if not tracker_df.empty else pd.DataFrame(columns=INTERVENTION_COLUMNS)

    route_comms = sorted(route_trips["Commodity"].dropna().unique()) if not route_trips.empty else []
    comm_tags = [f"commodity={c}" for c in route_comms]
    if not rules_df.empty and comm_tags:
        pattern_mask = rules_df["antecedent_str"].apply(lambda s: any(tag in str(s) for tag in comm_tags))
        route_patterns = rules_df[pattern_mask].head(10)
    else:
        route_patterns = rules_df.head(5) if not rules_df.empty else pd.DataFrame()

    # Commodity rules, alerts, anomalies, and confidence summary for this single route
    comm_rules_rows = []
    for c in route_comms:
        r = comm_cfg["commodities"].get(c, comm_cfg["commodities"]["other"])
        comm_rules_rows.append({
            "Commodity": c,
            "Safe_Temp_C": f"{r['tmin_c']} to {r['tmax_c']} C",
            "Chilling_Limit_C": r["chilling_limit_c"],
            "Preferred_Storage": r["preferred_storage"],
            "Q10": r["q10"],
            "Ref_Shelf_Life_Hrs": r["ref_shelf_life_hours"],
            "Is_Placeholder": r["is_placeholder"],
        })

    route_alerts = route_trips[route_trips["Alert_Count"] > 0] if (not route_trips.empty and "Alert_Count" in route_trips.columns) else pd.DataFrame()
    route_anomalies = route_trips[route_trips["Is_Anomaly"] == True] if (not route_trips.empty and "Is_Anomaly" in route_trips.columns) else pd.DataFrame()
    conf_ded = (
        route_trips["Confidence_Deductions"].value_counts().reset_index().rename(columns={"index": "Deduction", "Confidence_Deductions": "Deduction_Detail", "count": "Trips"})
        if not route_trips.empty and "Confidence_Deductions" in route_trips.columns
        else pd.DataFrame()
    )
    if not conf_ded.empty and "Deduction_Detail" in conf_ded.columns and "Trips" not in conf_ded.columns:
        conf_ded.columns = ["Confidence_Deductions", "Trips"]

    chilling_incomplete_cnt = (
        int(route_trips["Shelf_Life_Estimate_Incomplete"].sum())
        if not route_trips.empty and "Shelf_Life_Estimate_Incomplete" in route_trips.columns
        else (int(route_trips["Is_Chilling_Violation"].sum()) if not route_trips.empty and "Is_Chilling_Violation" in route_trips.columns else 0)
    )

    return {
        "route_id": route_id,
        "profile": profile_row.iloc[0].to_dict(),
        "monitoring_90d": route_mon.iloc[0].to_dict() if not route_mon.empty else {"Monitoring_Status": "Insufficient data"},
        "clusters": route_clusters,
        "trips": route_trips,
        "recommendations": route_recs,
        "patterns": route_patterns,
        "interventions": route_ints,
        "commodity_profiles": pd.DataFrame(comm_rules_rows),
        "alerts_trips": route_alerts,
        "anomalies_trips": route_anomalies,
        "confidence_deductions": conf_ded,
        "chilling_incomplete_count": chilling_incomplete_cnt,
    }


def run_phase9(default_budget_inr: float = 1000000.0) -> dict:
    """Execute Phase 9 offline analytics: Priority ranking, E6 tracker init, E7 sensitivity, E10 monitoring, I5 tables."""
    root = get_project_root()
    cfg = load_project_config(root / "config" / "project_config.json")
    risk_cfg = load_risk_config(root / "config" / "risk_config.json")
    processed_dir = root / cfg["paths"]["processed_data_dir"]
    interventions_dir = root / cfg["paths"]["interventions_dir"]

    alerts_parquet = processed_dir / "alerts.parquet"
    recs_csv = processed_dir / "recommendations.csv"
    if not alerts_parquet.exists() or not recs_csv.is_file():
        raise FileNotFoundError("Missing Phase 8 outputs (alerts.parquet / recommendations.csv). Run Phase 8 first.")

    spark = create_spark_session("Phase9LoadAlertsParquet")
    try:
        trips_pdf = spark.read.parquet(str(alerts_parquet)).toPandas()
    finally:
        spark.stop()
    trips_pdf.to_csv(processed_dir / "trips_scored_alerts.csv", index=False)
    recs_df = pd.read_csv(recs_csv)
    tracker_csv = interventions_dir / "intervention_tracker.csv"
    tracker_df = ensure_intervention_tracker(tracker_csv)

    # 1. E5 Priority ranking & budget selection
    prioritized_df, budget_summary = compute_priority_and_budget_selection(recs_df, budget_inr=default_budget_inr)
    prioritized_df.to_csv(processed_dir / "priority_recommendations.csv", index=False)

    # 2. E7 Sensitivity analysis (+/-20% risk weights)
    sens_df = run_weight_sensitivity_analysis(trips_pdf, risk_cfg)
    sens_df.to_csv(processed_dir / "weight_sensitivity.csv", index=False)

    # Combine E7 trust metrics (weight sensitivity + K-Means seed stability + FP-Growth summary)
    kmeans_sum_path = processed_dir / "kmeans_summary.json"
    fpg_sum_path = processed_dir / "fpgrowth_summary.json"
    kmeans_sum = json.loads(kmeans_sum_path.read_text(encoding="utf-8")) if kmeans_sum_path.is_file() else {}
    fpg_sum = json.loads(fpg_sum_path.read_text(encoding="utf-8")) if fpg_sum_path.is_file() else {}

    trust_report = {
        "weight_sensitivity_max_mean_change": round(float(sens_df["Mean_Abs_Risk_Change"].max()), 3),
        "weight_sensitivity_max_band_shift_pct": round(float(sens_df["Trips_Changing_Band_Pct"].max()), 2),
        "kmeans_chosen_k": kmeans_sum.get("chosen_k"),
        "kmeans_seed_stability": kmeans_sum.get("seed_stability", []),
        "fpgrowth_rules_count": fpg_sum.get("high_loss_rules_count"),
        "fpgrowth_provenance_warning": fpg_sum.get("provenance_warning"),
    }
    with (processed_dir / "model_trust_report.json").open("w", encoding="utf-8") as f:
        json.dump(trust_report, f, indent=2)

    # 3. E10 90-day monitoring
    mon_df = compute_90day_monitoring(trips_pdf, tracker_df)
    mon_df.to_csv(processed_dir / "route_monitoring_90d.csv", index=False)
    mon_counts = mon_df["Monitoring_Status"].value_counts().to_dict()

    # 4. I5 & E4 summary tables for fast dashboard loading (no Spark rerun)
    agg_counts = build_dashboard_aggregates(trips_pdf, processed_dir)

    # 5. Also save a lightweight dashboard-ready Parquet/CSV copy of trips if needed (alerts.parquet already exists)
    summary = {
        "budget_selection_default": budget_summary,
        "monitoring_90d_counts": {str(k): int(v) for k, v in mon_counts.items()},
        "sensitivity_rows": int(len(sens_df)),
        "aggregates_generated": agg_counts,
        "tracker_csv": str(tracker_csv),
    }
    with (processed_dir / "phase9_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    logger.info("Phase 9 analytics complete: %s", summary)
    return summary


if __name__ == "__main__":
    out = run_phase9()
    print("PHASE 9 ANALYTICS COMPLETE")
    print(json.dumps(out, indent=2))
