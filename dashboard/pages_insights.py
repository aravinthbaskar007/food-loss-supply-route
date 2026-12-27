"""Pages 8 to 14 of the upgraded Food-Loss Supply Route Dashboard."""

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from dashboard.data_loader import (
    make_bar_chart,
    make_line_chart,
    render_page_header,
    show_no_data,
)
from src.analytics_and_simulation import (
    compute_90day_monitoring,
    compute_priority_and_budget_selection,
    get_route_intelligence,
    record_and_evaluate_intervention,
)


def page_8_seasonal(data: dict) -> None:
    """Page 8: Loss by month, season, commodity, route, and cluster from pipeline data."""
    trips = data["trips"]
    render_page_header(
        "🌦️ 8. Seasonal & Multi-Slice Loss Patterns (I5)",
        "Analyze food loss across Indian seasons (Winter Jan-Feb, Summer Mar-May, Monsoon Jun-Sep, Post-monsoon Oct-Dec), months, commodities, routes, and clusters.",
        trips,
        "Computed From Dataset Only",
    )

    if trips.empty:
        show_no_data("No trip data loaded.")
        return

    f1, f2 = st.columns(2)
    sel_seasons = f1.multiselect(
        "Filter Seasons",
        ["Winter", "Summer", "Monsoon", "Post-monsoon"],
        default=["Winter", "Summer", "Monsoon", "Post-monsoon"],
        key="p8_season",
    )
    sel_comms = f2.multiselect(
        "Filter Commodities",
        sorted(trips["Commodity"].dropna().unique()),
        default=sorted(trips["Commodity"].dropna().unique()),
        key="p8_comm",
    )

    sub = trips[trips["Season"].isin(sel_seasons) & trips["Commodity"].isin(sel_comms)]
    if sub.empty:
        show_no_data("No trips match the selected Season and Commodity filters.")
        return

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Filtered Trips", f"{len(sub):,}")
    m2.metric("Avg Food Loss %", f"{sub['Food_Loss_Percentage'].mean():.2f}%")
    m3.metric("Avg Temp (C)", f"{sub['Temperature'].mean():.1f} C")
    m4.metric("Avg Risk Score", f"{sub['Risk_Score'].mean():.1f}")

    by_season = sub.groupby("Season", as_index=False).agg(Trip_Count=("Trip_ID", "count"), Avg_Loss_Pct=("Food_Loss_Percentage", "mean"), Avg_Temp_C=("Temperature", "mean")).round(2)
    by_month = sub.groupby("Year_Month", as_index=False).agg(Trip_Count=("Trip_ID", "count"), Avg_Loss_Pct=("Food_Loss_Percentage", "mean")).sort_values("Year_Month").round(2)
    by_comm = sub.groupby("Commodity", as_index=False).agg(Trip_Count=("Trip_ID", "count"), Avg_Loss_Pct=("Food_Loss_Percentage", "mean"), Total_Lost_KG=("Lost_KG", "sum")).sort_values("Avg_Loss_Pct", ascending=False).round(2)
    by_route = sub.groupby(["Route_ID", "Source", "Destination"], as_index=False).agg(Trip_Count=("Trip_ID", "count"), Avg_Loss_Pct=("Food_Loss_Percentage", "mean"), Total_Lost_KG=("Lost_KG", "sum")).sort_values("Avg_Loss_Pct", ascending=False).round(2)
    by_cluster = sub.groupby(["Cluster_ID", "Cluster_Name"], as_index=False).agg(Trip_Count=("Trip_ID", "count"), Avg_Loss_Pct=("Food_Loss_Percentage", "mean")).sort_values("Avg_Loss_Pct", ascending=False).round(2)

    t_sm, t_crc = st.tabs(["Month & Season", "Commodity, Route & Cluster"])
    with t_sm:
        c1, c2 = st.columns(2)
        with c1:
            st.pyplot(make_bar_chart(by_season, "Season", "Avg_Loss_Pct", "Average Food Loss % by Season", "Avg Loss %", "#2E7D32", 0))
            st.dataframe(by_season, use_container_width=True)
        with c2:
            st.pyplot(make_line_chart(by_month, "Year_Month", "Avg_Loss_Pct", "Monthly Average Food Loss %", "Avg Loss %", "#1B5E20", 45))
            st.dataframe(by_month, use_container_width=True)
    with t_crc:
        c3, c4 = st.columns(2)
        with c3:
            st.pyplot(make_bar_chart(by_comm, "Commodity", "Avg_Loss_Pct", "Loss % by Commodity (Filtered)", "Avg Loss %", "#388E3C", 10))
            st.dataframe(by_comm, use_container_width=True)
        with c4:
            st.pyplot(make_bar_chart(by_cluster, "Cluster_ID", "Avg_Loss_Pct", "Loss % by K-Means Cluster", "Avg Loss %", "#EF6C00", 0))
            st.dataframe(by_cluster, use_container_width=True)
        st.subheader("Top 15 Routes by Average Loss % (Filtered)")
        st.dataframe(by_route.head(15), use_container_width=True)


def page_9_alerts_anomalies(data: dict) -> None:
    """Page 9: Alerts (I6) labeled 'demonstration monitoring' unless live sensors exist, and non-destructive Anomalies (E11)."""
    trips = data["trips"]
    a_sum = data["alerts_summary"]
    anom_sum = data["anomaly_summary"]

    render_page_header(
        "🚨 9. Alerts (I6) & Anomaly Detection (E11)",
        "Flags temperature limit breaches, duration overruns, high-loss cluster exposure, and IQR (1.5) / Z-score (>3) anomalies without ever deleting records.",
        trips,
        "Flagged Only — 0 Rows Deleted",
    )

    if trips.empty:
        show_no_data("No alert or anomaly outputs found.")
        return

    rt_cnt = int(a_sum.get("realtime_sensor_alerts", 0))
    demo_cnt = int(a_sum.get("demonstration_alerts", len(trips)))
    mode_banner = (
        f"Live Sensor Mode Active ({rt_cnt:,} real-time trips)."
        if rt_cnt > 0
        else f"DEMONSTRATION MONITORING — No live real-time sensor stream connected; {demo_cnt:,} trips are evaluated in demonstration monitoring mode."
    )
    st.warning(mode_banner)

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Trips With Alerts", f"{a_sum.get('trips_with_alerts', 0):,}")
    c2.metric("Temp Limit Alerts", f"{a_sum.get('temp_limit_alerts', 0):,}")
    c3.metric("Over Planned Duration", f"{a_sum.get('over_planned_duration_alerts', 0):,}")
    c4.metric("High-Loss Cluster", f"{a_sum.get('high_loss_cluster_alerts', 0):,}")
    c5.metric("Anomalies Flagged (0 deleted)", f"{anom_sum.get('total_anomalies_flagged', 0):,}")

    # Anomaly breakdown bar chart
    anom_types = anom_sum.get("counts_by_type", {})
    if anom_types:
        at_df = pd.DataFrame([{"Anomaly_Type": k, "Trips": v} for k, v in anom_types.items()])
        st.pyplot(make_bar_chart(at_df, "Anomaly_Type", "Trips", "Flagged Anomalies by Type (IQR 1.5 & Z > 3)", "Flagged Trips", "#D84315", 10))

    tab_a, tab_b = st.tabs(["Active Alerts", "Flagged Anomalies (IQR 1.5 / Z > 3)"])
    with tab_a:
        fa1, fa2 = st.columns(2)
        sev = fa1.multiselect("Alert Severity", ["Critical", "High", "Medium", "None"], default=["Critical", "High"], key="p9_sev")
        search_a = fa2.text_input("Search Route_ID / Trip_ID", "", key="p9_search_a").strip().lower()
        a_view = trips[trips["Alert_Severity"].isin(sev)]
        if search_a:
            a_view = a_view[a_view["Route_ID"].astype(str).str.lower().str.contains(search_a, na=False) | a_view["Trip_ID"].astype(str).str.lower().str.contains(search_a, na=False)]
        if a_view.empty:
            show_no_data("No alert rows match your filters.")
        else:
            st.caption(f"Showing {min(300, len(a_view)):,} of {len(a_view):,} matching alert rows.")
            st.dataframe(
                a_view[["Trip_ID", "Route_ID", "Commodity", "Date", "Temperature", "Duration_Hours",
                        "Planned_Duration_Hours", "Alert_Severity", "Alert_Types", "Alert_Mode"]].head(300),
                use_container_width=True,
            )

    with tab_b:
        anom_df = trips[trips["Is_Anomaly"] == True]
        anom_filter = st.text_input("Filter Anomaly Reason (e.g. temp_spike, long_duration, odd_loss)", "", key="p9_anom_q").strip().lower()
        if anom_filter:
            anom_df = anom_df[anom_df["Anomaly_Reasons"].astype(str).str.lower().str.contains(anom_filter, na=False)]
        if anom_df.empty:
            show_no_data("No anomalous trips match your filter.")
        else:
            st.caption(f"Showing {min(300, len(anom_df)):,} of {len(anom_df):,} anomalous trips (0 deleted).")
            st.dataframe(
                anom_df[["Trip_ID", "Route_ID", "Commodity", "Temperature", "Duration_Hours",
                         "Quantity_KG", "Food_Loss_Percentage", "Anomaly_Reasons", "Record_Type"]].head(300),
                use_container_width=True,
            )


def page_10_temp_shelf_life(data: dict) -> None:
    """Page 10: Degree-Hours (E2), Q10 Shelf-Life Used (E3), limits, chilling incomplete flags, and history."""
    trips = data["trips"]
    comm_cfg = data["commodities_cfg"]

    render_page_header(
        "🌡️ 10. Temperature Exposure & Q10 Shelf-Life Analysis (E2, E3)",
        "Tracks Degree-Hours above/below commodity limits, Q10 thermal aging (for T >= chilling limit), chilling risk incomplete estimates, and placeholder flags.",
        trips,
        "Unverified Q10 & Reference Shelf-Life Values Marked Placeholders",
    )

    if trips.empty:
        show_no_data("No temperature/shelf-life data loaded.")
        return

    incomplete_col = "Shelf_Life_Estimate_Incomplete" if "Shelf_Life_Estimate_Incomplete" in trips.columns else "Is_Chilling_Violation"
    incomplete_cnt = int(trips[incomplete_col].sum())
    seg_cnt = int((trips["Degree_Hours_Method"] == "Sensor_Segments").sum()) if "Degree_Hours_Method" in trips.columns else 0

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Avg Degree-Hours", f"{trips['Degree_Hours'].mean():.1f} C·h")
    c2.metric("Avg Shelf-Life Used", f"{trips['Shelf_Life_Used_Pct'].mean():.2f}%")
    c3.metric("Chilling Risk (Incomplete Est.)", f"{incomplete_cnt:,}")
    c4.metric("Sensor-Segment Trips", f"{seg_cnt:,} / {len(trips):,}")

    comm_sel = st.multiselect(
        "Filter Commodities",
        sorted(trips["Commodity"].dropna().unique()),
        default=sorted(trips["Commodity"].dropna().unique()),
        key="p10_comm",
    )
    sub = trips[trips["Commodity"].isin(comm_sel)]
    if sub.empty:
        show_no_data("No trips for selected commodities.")
        return

    by_stor = sub.groupby("Storage_Type", as_index=False)[["Degree_Hours", "Shelf_Life_Used_Pct", "Food_Loss_Percentage"]].mean().round(2)
    col1, col2 = st.columns(2)
    with col1:
        st.pyplot(make_bar_chart(by_stor, "Storage_Type", "Degree_Hours", "Avg Degree-Hours by Storage Type", "Degree-Hours", "#E65100", 0))
    with col2:
        st.pyplot(make_bar_chart(by_stor, "Storage_Type", "Shelf_Life_Used_Pct", "Avg Shelf-Life Used % by Storage Type", "Shelf-Life Used %", "#2E7D32", 0))

    st.subheader("Configured Q10, Tref, Reference Hours & Chilling Limits (Placeholders Flagged)")
    ref_rows = []
    for k, r in comm_cfg["commodities"].items():
        ref_rows.append({
            "Rule_Key": k,
            "Tmin_C": r["tmin_c"],
            "Tmax_C": r["tmax_c"],
            "Chilling_Limit_C": r["chilling_limit_c"],
            "Q10": r["q10"],
            "Tref_C": r["tref_c"],
            "Ref_Shelf_Life_Hours": r["ref_shelf_life_hours"],
            "Is_Placeholder": r["is_placeholder"],
            "Source": r["source"],
        })
    st.dataframe(pd.DataFrame(ref_rows), use_container_width=True)

    st.subheader("Trip Thermal History & Chilling-Incomplete Samples")
    show_only_chill = st.checkbox("Show only Chilling Risk / Incomplete Estimates", value=False, key="p10_chill_only")
    hist_view = sub[sub[incomplete_col] == True] if show_only_chill else sub
    if hist_view.empty:
        show_no_data("No chilling-risk trips match the current filter.")
    else:
        cols = [c for c in ["Trip_ID", "Route_ID", "Date", "Commodity", "Temperature", "Tmin_C", "Tmax_C",
                            "Chilling_Limit_C", "Degree_Hours", "Shelf_Life_Used_Pct", "Chilling_Exposure_Hours",
                            "Shelf_Life_Status", "Degree_Hours_Method"] if c in hist_view.columns]
        st.dataframe(hist_view[cols].head(250), use_container_width=True)


def page_11_economic_sdg2(data: dict) -> None:
    """Page 11: Economic Loss (E4), SDG 2 context, and Priority Budget Selection (E5)."""
    trips = data["trips"]
    recs = data["recommendations"]
    risk_cfg = data["risk_cfg"]

    render_page_header(
        "💰 11. Economic Loss, Priority Ranking & SDG 2 Impact (E4, E5)",
        "Quantifies lost produce (kg), estimated rupee value (Modal_Price / 100), and budget prioritization by Priority Index per Rupee. Priority Index ranks exposure, NOT predicted savings.",
        trips,
        "SDG 2: Zero Hunger",
    )

    if trips.empty:
        show_no_data("No economic loss data available.")
        return

    total_lost_kg = float(trips["Lost_KG"].sum())
    total_val = float(trips["Lost_Value_INR"].fillna(0.0).sum())
    c1, c2, c3 = st.columns(3)
    c1.metric("Total Lost Produce", f"{total_lost_kg:,.1f} kg")
    c2.metric("Estimated Value Lost", f"Rs. {total_val:,.0f}")
    c3.metric("Avg Exposure Per Trip", f"Rs. {total_val / max(1, len(trips)):,.0f}")

    st.info(
        "SDG 2 Relevance: Reducing transport spoilage along high-exposure fruit and vegetable corridors helps preserve available nutritious food supply and farmer income. "
        "Note: Priority ranking highlights highest economic exposure per rupee; it is NOT a guaranteed or predicted monetary saving."
    )

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Economic Loss by Commodity")
        by_comm = data["loss_by_commodity"]
        if not by_comm.empty:
            st.pyplot(make_bar_chart(by_comm, "Commodity", "Total_Lost_Value_INR", "Est. Economic Loss (INR) by Commodity", "INR", "#2E7D32", 10))
            st.dataframe(by_comm[["Commodity", "Total_Quantity_KG", "Total_Lost_KG", "Total_Lost_Value_INR"]], use_container_width=True)
    with col_b:
        st.subheader("Top 15 Routes by Economic Loss")
        by_route = data["loss_by_route"]
        if not by_route.empty:
            top10 = by_route.head(10)
            st.pyplot(make_bar_chart(top10, "Route_ID", "Total_Lost_Value_INR", "Top 10 Routes by Est. Economic Loss (INR)", "INR", "#EF6C00", 25))
            st.dataframe(by_route[["Route_ID", "Source", "Destination", "Total_Lost_KG", "Total_Lost_Value_INR"]].head(15), use_container_width=True)

    st.subheader("Intervention Priority Ranking & Budget Selection (Editable Costs)")
    default_costs = risk_cfg.get("intervention_costs_inr", {})
    cost_cols = st.columns(max(1, len(default_costs)))
    edited_costs = {}
    for idx, (itype, cval) in enumerate(default_costs.items()):
        edited_costs[itype] = cost_cols[idx].number_input(
            f"{itype.replace('_', ' ')} (Rs.)",
            min_value=1000.0,
            max_value=5000000.0,
            value=float(cval),
            step=10000.0,
            key=f"p11_cost_{itype}",
        )

    budget_inr = st.number_input("Available Intervention Budget (Rs.)", min_value=50000.0, max_value=50000000.0, value=1000000.0, step=50000.0, key="p11_budget")
    if recs.empty:
        show_no_data("No recommendations available to prioritize.")
        return

    ranked, bsum = compute_priority_and_budget_selection(recs, budget_inr=budget_inr, cost_map=edited_costs)
    b1, b2, b3 = st.columns(3)
    b1.metric("Selected Interventions", f"{bsum['selected_count']} / {bsum['total_candidates']}")
    b2.metric("Budget Allocated", f"Rs. {bsum['allocated_inr']:,.0f}")
    b3.metric("Remaining Budget", f"Rs. {bsum['remaining_inr']:,.0f}")
    st.warning(bsum["disclaimer"])
    selected_df = ranked[ranked["Selected_In_Budget"]]
    if selected_df.empty:
        show_no_data("Budget is lower than the minimum intervention cost.")
    else:
        st.dataframe(
            selected_df[
                ["Priority_Rank", "Route_ID", "Commodity", "Intervention_Type", "Current_Risk_Score",
                 "Intervention_Cost_INR", "Priority_Index", "Index_Per_Rupee", "Priority_Note"]
            ],
            use_container_width=True,
        )


def page_12_interventions(data: dict) -> None:
    """Page 12: CSV Intervention Tracker (E6) and 90-Day Route Monitoring (E10)."""
    trips = data["trips"]
    tracker_path = data["paths"]["interventions"] / "intervention_tracker.csv"

    render_page_header(
        "📝 12. Intervention Tracker (E6) & 90-Day Monitoring (E10)",
        "Log interventions to CSV, evaluate before/after loss & alerts on matching route, commodity, and season (NO causation claimed), and inspect 90-day risk trends.",
        trips,
        "Observational Before/After Only — Claims No Causation",
    )

    if trips.empty:
        show_no_data("No trip data loaded.")
        return

    st.subheader("Log a New Intervention (Saved to CSV)")
    with st.form("log_intervention_form"):
        f1, f2, f3 = st.columns(3)
        r_id = f1.selectbox("Route ID", sorted(trips["Route_ID"].unique()), key="p12_rid")
        comm = f2.selectbox("Commodity", sorted(trips["Commodity"].unique()), key="p12_comm")
        season = f3.selectbox("Season", ["Winter", "Summer", "Monsoon", "Post-monsoon"], key="p12_season")
        f4, f5 = st.columns(2)
        i_type = f4.selectbox("Intervention Type", list(data["risk_cfg"]["intervention_costs_inr"].keys()), key="p12_type")
        i_date = f5.date_input("Intervention Date", value=pd.to_datetime("2025-06-01").date(), key="p12_date")
        desc = st.text_input("Description", value="Pre-cooling and insulated container dispatch", key="p12_desc")
        submitted = st.form_submit_button("Save Intervention & Compute Before/After")

    if submitted:
        _, new_entry = record_and_evaluate_intervention(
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
    st.subheader("Logged Interventions History (Same Commodity & Season Comparison)")
    if tracker_df.empty:
        show_no_data("No interventions logged yet. Use the form above to record one.")
    else:
        st.dataframe(tracker_df, use_container_width=True)
        valid_ba = tracker_df.dropna(subset=["Avg_Loss_Before_Pct", "Avg_Loss_After_Pct"])
        if not valid_ba.empty:
            latest = valid_ba.iloc[-1]
            ba_chart_df = pd.DataFrame([
                {"Window": "Before Intervention", "Avg_Loss_Pct": float(latest["Avg_Loss_Before_Pct"])},
                {"Window": "After Intervention", "Avg_Loss_Pct": float(latest["Avg_Loss_After_Pct"])},
            ])
            st.pyplot(make_bar_chart(ba_chart_df, "Window", "Avg_Loss_Pct", f"Latest Intervention Observational Comparison ({latest['Intervention_ID']} - NO Causation)", "Avg Loss %", "#2E7D32", 0))

    st.subheader("90-Day Route Monitoring (Last 90 Days vs Previous 90 Days)")
    mon = compute_90day_monitoring(trips, tracker_df)
    m_counts = mon["Monitoring_Status"].value_counts().to_dict()
    mc1, mc2, mc3, mc4 = st.columns(4)
    mc1.metric("Worsening (+5 pts)", m_counts.get("Worsening", 0))
    mc2.metric("Improving (-5 pts)", m_counts.get("Improving", 0))
    mc3.metric("Stable", m_counts.get("Stable", 0))
    mc4.metric("Insufficient data", m_counts.get("Insufficient data", 0))
    st.dataframe(
        mon[["Route_ID", "Source", "Destination", "Monitoring_Status", "Risk_Last90", "Risk_Prev90",
             "Risk_Change_90d", "Temp_Last90", "Duration_Last90", "Loss_Last90", "Logged_Interventions"]],
        use_container_width=True,
    )


def page_13_route_intelligence(data: dict) -> None:
    """Page 13: Single Route ID comprehensive Intelligence View (E12) using fast cached lookups."""
    routes = data["route_profiles"]
    render_page_header(
        "🧭 13. One-Route Intelligence View (E12)",
        "Select a single Route ID to inspect details, trips, commodity profiles, risk, clusters, patterns, temperature, shelf life, loss, value, alerts, anomalies, recommendations, interventions, confidence, and 90-day trend.",
        data["trips"],
        "Instant Cached Lookup (No Spark Rerun)",
    )

    if routes.empty:
        show_no_data("Route profiles unavailable. Click 'Run pipeline'.")
        return

    route_ids = sorted(routes["Route_ID"].unique())
    selected_rid = st.selectbox("Select Route ID", route_ids, key="p13_route_id")
    intel = get_route_intelligence(selected_rid, data["paths"]["root"], preloaded_data=data)
    prof = intel["profile"]
    mon = intel["monitoring_90d"]
    rtrips = intel["trips"]

    # Row 1 & Row 2 KPIs covering Risk, Loss, Thermal, Alerts/Anomalies, Confidence & Trend
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Corridor & Trips", f"{prof['Source']} -> {prof['Destination']} ({int(prof['Total_Trips'])})")
    k2.metric("Risk Score & Band", f"{prof['Avg_Risk_Score']} ({prof['Route_Risk_Band']})")
    k3.metric("Avg Loss % & Lost KG", f"{prof['Avg_Loss_Pct']}% ({prof['Total_Lost_KG']:,.0f} kg)")
    k4.metric("Economic Value Lost", f"Rs. {prof['Total_Lost_Value_INR']:,.0f}")

    k5, k6, k7, k8 = st.columns(4)
    k5.metric("Avg Temp & Degree-Hrs", f"{prof['Avg_Temperature_C']} C | {prof['Avg_Degree_Hours']} C·h")
    k6.metric("Shelf-Life Used % (Incomp.)", f"{prof['Avg_Shelf_Life_Used_Pct']}% ({intel['chilling_incomplete_count']})")
    k7.metric("Alerts / Anomalies", f"{len(intel['alerts_trips'])} alerts / {len(intel['anomalies_trips'])} anom.")
    k8.metric("Confidence & 90d Trend", f"{prof['Avg_Confidence_Score']} ({prof['Route_Confidence_Band']}) | {mon.get('Monitoring_Status', 'Insufficient data')}")

    # 90-day trend details + Commodity profiles
    col_t1, col_t2 = st.columns(2)
    with col_t1:
        st.subheader("90-Day Monitoring Comparison (Last 90d vs Prev 90d)")
        if mon:
            st.dataframe(pd.DataFrame([mon])[[c for c in ["Monitoring_Status", "Trips_Last90", "Trips_Prev90", "Risk_Last90", "Risk_Prev90", "Risk_Change_90d", "Loss_Last90", "Loss_Prev90", "Temp_Last90", "Duration_Last90"] if c in mon]], use_container_width=True)
        else:
            show_no_data("Insufficient data for 90-day trend.")
    with col_t2:
        st.subheader("Commodity Profiles on Route")
        if not intel["commodity_profiles"].empty:
            st.dataframe(intel["commodity_profiles"], use_container_width=True)
        else:
            show_no_data("No commodity profile rows.")

    col_m1, col_m2 = st.columns(2)
    with col_m1:
        st.subheader("Cluster Assignments")
        if not intel["clusters"].empty:
            st.dataframe(intel["clusters"][["Commodity", "Trip_Count", "Cluster_Name", "Avg_Loss_Pct", "Avg_Degree_Hours", "Is_High_Loss_Cluster"]], use_container_width=True)
        else:
            show_no_data("No cluster assignments.")
    with col_m2:
        st.subheader("Matched FP-Growth Patterns")
        if not intel["patterns"].empty:
            st.dataframe(intel["patterns"][["antecedent_str", "consequent_str", "support", "confidence", "lift"]], use_container_width=True)
        else:
            show_no_data("No matching FP-Growth patterns.")

    st.subheader("Route-Specific Recommendations")
    if not intel["recommendations"].empty:
        st.dataframe(intel["recommendations"][["Commodity", "Intervention_Type", "Intervention", "Problem", "Pattern", "Expected_Improvement"]], use_container_width=True)
    else:
        show_no_data("No recommendations for this route.")

    col_a1, col_a2 = st.columns(2)
    with col_a1:
        st.subheader("Flagged Anomalies on Route")
        if intel["anomalies_trips"].empty:
            show_no_data("0 anomalies flagged on this route.")
        else:
            st.dataframe(intel["anomalies_trips"][["Trip_ID", "Date", "Commodity", "Temperature", "Food_Loss_Percentage", "Anomaly_Reasons"]], use_container_width=True)
    with col_a2:
        st.subheader("Data Confidence Deductions & Interventions")
        if not intel["confidence_deductions"].empty:
            st.dataframe(intel["confidence_deductions"], use_container_width=True)
        if intel["interventions"].empty:
            show_no_data("No interventions logged for this Route ID.")
        else:
            st.dataframe(intel["interventions"], use_container_width=True)

    st.subheader(f"Trips on {selected_rid} ({len(rtrips)} total)")
    if rtrips.empty:
        show_no_data("No trip rows for this route.")
    else:
        show_cols = [c for c in ["Trip_ID", "Date", "Commodity", "Temperature", "Duration_Hours",
                                 "Storage_Type", "Food_Loss_Percentage", "Risk_Score", "Risk_Band",
                                 "Degree_Hours", "Shelf_Life_Used_Pct", "Shelf_Life_Status",
                                 "Confidence_Score", "Alert_Types", "Record_Type"] if c in rtrips.columns]
        st.dataframe(rtrips[show_cols].head(100), use_container_width=True)


def page_14_model_trust_confidence(data: dict) -> None:
    """Page 14: Data Confidence deductions, K-Means stability, FP-Growth metrics, and renormalized weight sensitivity."""
    trips = data["trips"]
    risk_sum = data["risk_summary"]
    trust = data["trust_report"]
    sens = data["weight_sensitivity"]
    fpg_sum = data["fpg_summary"]
    fpg_rules = data["fpg_rules"]

    render_page_header(
        "🛡️ 14. Model Trust, Renormalized Sensitivity (E7) & Data Confidence (E8)",
        "Inspect non-probabilistic Data Confidence deductions (80+ High, 50-79 Medium, <50 Low), K-Means multi-seed stability, FP-Growth summary metrics, and +/-20% renormalized risk weight sensitivity (weights sum to 1).",
        trips,
        "Confidence Is Completeness/Provenance, NOT a Probability",
    )

    if trips.empty:
        show_no_data("No scored trips loaded.")
        return

    st.warning(risk_sum.get("confidence_note", "Data Confidence is a completeness/provenance score (0-100), NOT a probability."))
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Avg Trip Data Confidence", f"{risk_sum.get('avg_trip_confidence_score', 0):.2f} / 100")
    c2.metric("Max Sensitivity Mean Shift", f"{trust.get('weight_sensitivity_max_mean_change', 0)} pts")
    c3.metric("K-Means Chosen k", str(trust.get("kmeans_chosen_k", "-")))
    c4.metric("FP-Growth Rules (lift>1)", str(trust.get("fpgrowth_rules_count", len(fpg_rules))))

    st.subheader("Data Confidence Band Breakdown & Deduction Reasons (E8)")
    col1, col2 = st.columns(2)
    with col1:
        conf_order = ["High", "Medium", "Low"]
        conf_counts = trips["Confidence_Band"].value_counts().reindex(conf_order, fill_value=0).reset_index()
        conf_counts.columns = ["Confidence_Band", "Trips"]
        st.pyplot(make_bar_chart(conf_counts, "Confidence_Band", "Trips", "Trips by Data Confidence Band", "Trips", "#2E7D32", 0))
    with col2:
        ded_counts = trips["Confidence_Deductions"].value_counts().head(10).reset_index()
        ded_counts.columns = ["Confidence_Deductions", "Trips"]
        st.dataframe(ded_counts, use_container_width=True)

    st.subheader("Risk Formula Weight Sensitivity (+/-20%, Renormalized So Weights Sum to 1.0)")
    if not sens.empty:
        st.dataframe(sens, use_container_width=True)
    else:
        show_no_data("Sensitivity table missing.")

    col_s1, col_s2 = st.columns(2)
    with col_s1:
        st.subheader("K-Means Multi-Seed Stability (E7)")
        seed_df = pd.DataFrame(trust.get("kmeans_seed_stability", []))
        if not seed_df.empty:
            st.dataframe(seed_df, use_container_width=True)
        else:
            show_no_data("K-Means stability data missing.")
    with col_s2:
        st.subheader("FP-Growth Summary Metrics")
        if not fpg_rules.empty:
            fpg_metrics_df = pd.DataFrame([{
                "High_Loss_Rules_Count": len(fpg_rules),
                "Min_Support": round(float(fpg_rules["support"].min()), 4),
                "Max_Support": round(float(fpg_rules["support"].max()), 4),
                "Mean_Confidence": round(float(fpg_rules["confidence"].mean()), 4),
                "Max_Confidence": round(float(fpg_rules["confidence"].max()), 4),
                "Mean_Lift": round(float(fpg_rules["lift"].mean()), 4),
                "Max_Lift": round(float(fpg_rules["lift"].max()), 4),
                "Total_Frequent_Itemsets": fpg_sum.get("total_frequent_itemsets", "-"),
            }])
            st.dataframe(fpg_metrics_df, use_container_width=True)
        else:
            show_no_data("FP-Growth rules missing.")
