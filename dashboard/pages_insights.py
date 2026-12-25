"""Pages 8 to 14 of the Streamlit Dashboard."""

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from dashboard.data_loader import make_bar_chart, render_provenance_badge
from src.analytics_and_simulation import (
    compute_90day_monitoring,
    compute_priority_and_budget_selection,
    get_route_intelligence,
    record_and_evaluate_intervention,
)


def page_8_seasonal(data: dict) -> None:
    """Page 8: Seasonal and monthly loss patterns from observed/pipeline data (I5)."""
    st.header("8. Seasonal & Monthly Loss Patterns (I5)")
    render_provenance_badge(data["trips"], "Winter Jan-Feb | Summer Mar-May | Monsoon Jun-Sep | Post-monsoon Oct-Dec")

    by_season = data["loss_by_season"]
    by_month = data["loss_by_month"]

    c1, c2 = st.columns(2)
    with c1:
        if not by_season.empty:
            st.pyplot(make_bar_chart(by_season, "Season", "Avg_Loss_Pct", "Average Food Loss % by Season", "Avg Loss %", "#2E7D32", 0))
            st.dataframe(by_season, use_container_width=True)
    with c2:
        if not by_season.empty:
            st.pyplot(make_bar_chart(by_season, "Season", "Avg_Temp_C", "Average Transit Temperature by Season", "Temp (C)", "#EF6C00", 0))

    if not by_month.empty:
        fig, ax = plt.subplots(figsize=(10, 3.6))
        ax.plot(by_month["Year_Month"], by_month["Avg_Loss_Pct"], marker="o", color="#2E7D32", label="Avg Loss %")
        ax.set_title("Monthly Average Food Loss % (From Pipeline Data Only)")
        ax.set_ylabel("Avg Loss %")
        ax.tick_params(axis="x", rotation=45, labelsize=8)
        ax.grid(True, linestyle="--", alpha=0.35)
        fig.tight_layout()
        st.pyplot(fig)
        st.dataframe(by_month, use_container_width=True)


def page_9_alerts_anomalies(data: dict) -> None:
    """Page 9: Alerts (I6) with strict Real-Time vs Demonstration labeling, and Anomalies (E11)."""
    st.header("9. Alerts (I6) & Anomaly Detection (E11)")
    trips = data["trips"]
    a_sum = data["alerts_summary"]
    anom_sum = data["anomaly_summary"]
    render_provenance_badge(trips, "Anomalies flagged via IQR (1.5) & Z-score (>3), NEVER deleted")

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Trips With Alerts", f"{a_sum.get('trips_with_alerts', 0):,}")
    c2.metric("Temp Limit Alerts", f"{a_sum.get('temp_limit_alerts', 0):,}")
    c3.metric("Over Duration Alerts", f"{a_sum.get('over_planned_duration_alerts', 0):,}")
    c4.metric("High-Loss Cluster", f"{a_sum.get('high_loss_cluster_alerts', 0):,}")
    c5.metric("Anomalies Flagged (0 deleted)", f"{anom_sum.get('total_anomalies_flagged', 0):,}")

    st.info(
        f"Alert Mode Breakdown — Real-Time (Actual Sensor): {a_sum.get('realtime_sensor_alerts', 0):,} | "
        f"Demonstration (Synthetic/Historical): {a_sum.get('demonstration_alerts', len(trips)):,}. "
        f"{a_sum.get('mode_label_rule', '')}"
    )

    tab_a, tab_b = st.tabs(["Active Alerts Table", "Flagged Anomalies (IQR 1.5 / Z > 3)"])
    with tab_a:
        sev = st.multiselect("Alert Severity", ["Critical", "High", "Medium", "None"], default=["Critical", "High"])
        a_view = trips[trips["Alert_Severity"].isin(sev)]
        st.dataframe(
            a_view[["Trip_ID", "Route_ID", "Commodity", "Date", "Temperature", "Duration_Hours",
                    "Planned_Duration_Hours", "Alert_Severity", "Alert_Types", "Alert_Mode"]].head(300),
            use_container_width=True,
        )
    with tab_b:
        anom_df = trips[trips["Is_Anomaly"] == True]
        st.caption(f"Total flagged anomalous trips: {len(anom_df):,} (0 deleted).")
        st.dataframe(
            anom_df[["Trip_ID", "Route_ID", "Commodity", "Temperature", "Duration_Hours",
                     "Quantity_KG", "Food_Loss_Percentage", "Anomaly_Reasons", "Record_Type"]].head(300),
            use_container_width=True,
        )


def page_10_temp_shelf_life(data: dict) -> None:
    """Page 10: Degree-Hours (E2) & Q10 Shelf-Life Used (E3) analysis."""
    st.header("10. Temperature Exposure & Shelf-Life Analysis (E2, E3)")
    trips = data["trips"]
    render_provenance_badge(trips, "Q10 & ref shelf-life placeholders flagged in config")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Avg Degree-Hours", f"{trips['Degree_Hours'].mean():.1f} C·h")
    c2.metric("Avg Shelf-Life Used", f"{trips['Shelf_Life_Used_Pct'].mean():.2f}%")
    c3.metric("Trips > Chilling Violation", f"{int(trips['Is_Chilling_Violation'].sum()):,}")
    seg_cnt = int((trips["Degree_Hours_Method"] == "Sensor_Segments").sum()) if "Degree_Hours_Method" in trips.columns else 0
    c4.metric("Sensor-Segment Trips", f"{seg_cnt:,} / {len(trips):,}")

    by_stor = trips.groupby("Storage_Type", as_index=False)[["Degree_Hours", "Shelf_Life_Used_Pct", "Food_Loss_Percentage"]].mean().round(2)
    col1, col2 = st.columns(2)
    with col1:
        st.pyplot(make_bar_chart(by_stor, "Storage_Type", "Degree_Hours", "Avg Degree-Hours by Storage Type", "Degree-Hours", "#E65100", 0))
    with col2:
        st.pyplot(make_bar_chart(by_stor, "Storage_Type", "Shelf_Life_Used_Pct", "Avg Shelf-Life Used % by Storage Type", "Shelf-Life Used %", "#2E7D32", 0))

    st.subheader("By-Commodity Thermal & Shelf-Life Metrics")
    st.dataframe(data["loss_by_commodity"][["Commodity", "Trip_Count", "Avg_Temp_C", "Avg_Degree_Hours", "Avg_Shelf_Life_Used_Pct", "Avg_Loss_Pct"]], use_container_width=True)


def page_11_economic_sdg2(data: dict) -> None:
    """Page 11: Economic Loss (E4), SDG 2 impact, and Priority Budget Selection (E5)."""
    st.header("11. Economic Loss, Priority Index & SDG 2 Impact (E4, E5)")
    trips = data["trips"]
    recs = data["recommendations"]
    risk_cfg = data["risk_cfg"]
    render_provenance_badge(trips, "SDG 2: Zero Hunger | Priority Index is NOT a predicted saving")

    total_lost_kg = float(trips["Lost_KG"].sum())
    total_val = float(trips["Lost_Value_INR"].fillna(0.0).sum())
    c1, c2, c3 = st.columns(3)
    c1.metric("Total Lost Produce", f"{total_lost_kg:,.1f} kg")
    c2.metric("Estimated Value Lost (Modal Price / 100)", f"Rs. {total_val:,.0f}")
    c3.metric("Estimated Per-Trip Loss Value", f"Rs. {total_val / max(1, len(trips)):,.0f}")

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Economic Loss by Commodity")
        st.dataframe(data["loss_by_commodity"][["Commodity", "Total_Quantity_KG", "Total_Lost_KG", "Total_Lost_Value_INR"]], use_container_width=True)
    with col_b:
        st.subheader("Top 15 Routes by Economic Loss")
        st.dataframe(data["loss_by_route"][["Route_ID", "Source", "Destination", "Total_Lost_KG", "Total_Lost_Value_INR"]].head(15), use_container_width=True)

    st.subheader("Intervention Priority Ranking & Budget Selection (Editable Costs, Index Per Rupee)")
    default_costs = risk_cfg.get("intervention_costs_inr", {})
    cost_cols = st.columns(len(default_costs))
    edited_costs = {}
    for idx, (itype, cval) in enumerate(default_costs.items()):
        edited_costs[itype] = cost_cols[idx].number_input(
            f"{itype.replace('_', ' ')} (Rs.)",
            min_value=1000.0,
            max_value=5000000.0,
            value=float(cval),
            step=10000.0,
        )

    budget_inr = st.number_input("Available Intervention Budget (Rs.)", min_value=50000.0, max_value=50000000.0, value=1000000.0, step=50000.0)
    if not recs.empty:
        ranked, bsum = compute_priority_and_budget_selection(recs, budget_inr=budget_inr, cost_map=edited_costs)
        b1, b2, b3 = st.columns(3)
        b1.metric("Selected Interventions", f"{bsum['selected_count']} / {bsum['total_candidates']}")
        b2.metric("Budget Allocated", f"Rs. {bsum['allocated_inr']:,.0f}")
        b3.metric("Remaining Budget", f"Rs. {bsum['remaining_inr']:,.0f}")
        st.warning(bsum["disclaimer"])
        st.dataframe(
            ranked[ranked["Selected_In_Budget"]][
                ["Priority_Rank", "Route_ID", "Commodity", "Intervention_Type", "Current_Risk_Score",
                 "Intervention_Cost_INR", "Priority_Index", "Index_Per_Rupee", "Priority_Note"]
            ],
            use_container_width=True,
        )


def page_12_interventions(data: dict) -> None:
    """Page 12: CSV Intervention Tracker (E6) and 90-Day Route Monitoring (E10)."""
    st.header("12. Intervention Tracker (E6) & 90-Day Monitoring (E10)")
    trips = data["trips"]
    tracker_path = data["paths"]["interventions"] / "intervention_tracker.csv"
    render_provenance_badge(trips, "Before/after comparisons are observational and claim NO causation")

    st.subheader("Log a New Intervention (Saved to CSV)")
    with st.form("log_intervention_form"):
        f1, f2, f3 = st.columns(3)
        r_id = f1.selectbox("Route ID", sorted(trips["Route_ID"].unique()))
        comm = f2.selectbox("Commodity", sorted(trips["Commodity"].unique()))
        season = f3.selectbox("Season", ["Winter", "Summer", "Monsoon", "Post-monsoon"])
        f4, f5 = st.columns(2)
        i_type = f4.selectbox("Intervention Type", list(data["risk_cfg"]["intervention_costs_inr"].keys()))
        i_date = f5.date_input("Intervention Date", value=pd.to_datetime("2025-06-01").date())
        desc = st.text_input("Description", value="Pre-cooling and insulated container dispatch")
        submitted = st.form_submit_button("Save Intervention & Compute Before/After")

    if submitted:
        updated_df, new_entry = record_and_evaluate_intervention(
            trips_df=trips,
            tracker_csv=tracker_path,
            route_id=r_id,
            commodity=comm,
            season=season,
            intervention_type=i_type,
            intervention_date=str(i_date),
            description=desc,
        )
        st.cache_data.clear()
        st.success(f"Saved {new_entry['Intervention_ID']} to `{tracker_path.name}`.")
        st.json(new_entry)

    tracker_df = pd.read_csv(tracker_path) if tracker_path.is_file() else data["tracker"]
    st.subheader("Logged Interventions History")
    if tracker_df.empty:
        st.info("No interventions logged yet. Use the form above to record one.")
    else:
        st.dataframe(tracker_df, use_container_width=True)

    st.subheader("90-Day Route Monitoring (Last 90 Days vs Previous 90 Days)")
    mon = compute_90day_monitoring(trips, tracker_df)
    m_counts = mon["Monitoring_Status"].value_counts().to_dict()
    mc1, mc2, mc3 = st.columns(3)
    mc1.metric("Worsening (+5 pts)", m_counts.get("Worsening", 0))
    mc2.metric("Improving (-5 pts)", m_counts.get("Improving", 0))
    mc3.metric("Stable", m_counts.get("Stable", 0))
    st.dataframe(
        mon[["Route_ID", "Source", "Destination", "Monitoring_Status", "Risk_Last90", "Risk_Prev90",
             "Risk_Change_90d", "Temp_Last90", "Duration_Last90", "Loss_Last90", "Logged_Interventions"]],
        use_container_width=True,
    )


def page_13_route_intelligence(data: dict) -> None:
    """Page 13: Single Route ID Intelligence View (E12)."""
    st.header("13. One-Route Intelligence View (E12)")
    routes = data["route_profiles"]
    render_provenance_badge(data["trips"])

    if routes.empty:
        st.warning("Route profiles unavailable.")
        return

    route_ids = sorted(routes["Route_ID"].unique())
    selected_rid = st.selectbox("Select Route ID", route_ids)
    intel = get_route_intelligence(selected_rid, data["paths"]["root"])
    prof = intel["profile"]
    mon = intel["monitoring_90d"]

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Corridor", f"{prof['Source']} -> {prof['Destination']}")
    k2.metric("Avg Risk Score", f"{prof['Avg_Risk_Score']} ({prof['Route_Risk_Band']})")
    k3.metric("Avg Loss %", f"{prof['Avg_Loss_Pct']}%")
    k4.metric("Lost Value", f"Rs. {prof['Total_Lost_Value_INR']:,.0f}")
    k5.metric("90-Day Trend", mon.get("Monitoring_Status", "N/A"))

    st.subheader("Cluster Assignments (Route-Commodity)")
    st.dataframe(intel["clusters"][["Commodity", "Trip_Count", "Cluster_Name", "Avg_Loss_Pct", "Avg_Degree_Hours", "Is_High_Loss_Cluster"]], use_container_width=True)

    st.subheader("Route-Specific Recommendations")
    st.dataframe(intel["recommendations"][["Commodity", "Intervention_Type", "Problem", "Pattern", "Expected_Improvement"]], use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Matched FP-Growth Patterns")
        st.dataframe(intel["patterns"][["antecedent_str", "consequent_str", "support", "confidence", "lift"]], use_container_width=True)
    with col2:
        st.subheader("Logged Interventions")
        if intel["interventions"].empty:
            st.info("No interventions logged for this Route ID.")
        else:
            st.dataframe(intel["interventions"], use_container_width=True)

    st.subheader(f"Recent Trips on {selected_rid} ({len(intel['trips'])} total)")
    st.dataframe(
        intel["trips"][["Trip_ID", "Date", "Commodity", "Temperature", "Duration_Hours",
                        "Storage_Type", "Food_Loss_Percentage", "Risk_Score", "Confidence_Score", "Alert_Types", "Record_Type"]].head(100),
        use_container_width=True,
    )


def page_14_model_trust_confidence(data: dict) -> None:
    """Page 14: Data Confidence (E8) deductions and Sensitivity & Stability (E7)."""
    st.header("14. Model Trust, Sensitivity (E7) & Data Confidence (E8)")
    trips = data["trips"]
    risk_sum = data["risk_summary"]
    trust = data["trust_report"]
    sens = data["weight_sensitivity"]
    render_provenance_badge(trips)

    st.warning(risk_sum.get("confidence_note", "Data Confidence is a completeness/provenance score (0-100), NOT a probability."))
    c1, c2, c3 = st.columns(3)
    c1.metric("Avg Trip Data Confidence", f"{risk_sum.get('avg_trip_confidence_score', 0):.2f} / 100")
    c2.metric("Max Weight Sensitivity (Mean Shift)", f"{trust.get('weight_sensitivity_max_mean_change', 0)} pts")
    c3.metric("K-Means Chosen k", str(trust.get("kmeans_chosen_k", "-")))

    st.subheader("Data Confidence Band Breakdown & Deduction Reasons (E8)")
    col1, col2 = st.columns(2)
    with col1:
        conf_counts = trips["Confidence_Band"].value_counts().reset_index()
        conf_counts.columns = ["Confidence_Band", "Trips"]
        st.pyplot(make_bar_chart(conf_counts, "Confidence_Band", "Trips", "Trips by Data Confidence Band", "Trips", "#2E7D32", 0))
    with col2:
        ded_counts = trips["Confidence_Deductions"].value_counts().head(10).reset_index()
        ded_counts.columns = ["Confidence_Deductions", "Trips"]
        st.dataframe(ded_counts, use_container_width=True)

    st.subheader("Risk Formula Weight Sensitivity (+/-20% Perturbations, E7)")
    if not sens.empty:
        st.dataframe(sens, use_container_width=True)

    st.subheader("K-Means Multi-Seed Stability (E7)")
    seed_df = pd.DataFrame(trust.get("kmeans_seed_stability", []))
    if not seed_df.empty:
        st.dataframe(seed_df, use_container_width=True)
