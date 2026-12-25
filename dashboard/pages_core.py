"""Pages 1 to 7 of the Streamlit Dashboard."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from dashboard.data_loader import make_bar_chart, render_provenance_badge
from src.analytics_and_simulation import simulate_what_if
from src.data_ingestion import validate_uploaded_trips_csv


def page_1_overview(data: dict) -> None:
    """Page 1: Overview KPIs, high/critical routes, lost kg & value, and data ratio."""
    st.header("1. Supply Route Food-Loss Overview")
    trips = data["trips"]
    routes = data["route_profiles"]
    q_sum = data["quality_summary"]
    render_provenance_badge(trips, "SDG 2: Zero Hunger | Offline Spark MLlib Outputs")

    if trips.empty:
        st.warning("No scored trip records found. Run the offline pipeline first.")
        return

    total_records = len(trips)
    avg_loss = float(trips["Food_Loss_Percentage"].mean())
    high_crit_routes = int(routes["Route_Risk_Band"].isin(["High", "Critical"]).sum()) if not routes.empty else 0
    total_lost_kg = float(trips["Lost_KG"].sum())
    total_lost_val = float(trips["Lost_Value_INR"].fillna(0.0).sum())
    actual_cnt = int(q_sum.get("actual_count", 0))
    synth_cnt = int(q_sum.get("synthetic_count", total_records))
    ratio = q_sum.get("actual_to_synthetic_ratio", 0.0)

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Clean Trips", f"{total_records:,}")
    c2.metric("Avg Food Loss %", f"{avg_loss:.2f}%")
    c3.metric("High & Critical Routes", f"{high_crit_routes} / {len(routes)}")
    c4.metric("Total Lost Produce", f"{total_lost_kg:,.0f} kg")
    c5.metric("Est. Economic Value", f"Rs. {total_lost_val:,.0f}")
    c6.metric("Actual : Synthetic", f"{actual_cnt} : {synth_cnt} ({ratio})")

    st.info(
        "Note: Records currently marked 'Synthetic' are generated for pipeline demonstration (seed=42) "
        "and are NOT measured field losses. Upload real CSVs on Page 2 to incorporate Actual observations."
    )

    col_a, col_b = st.columns(2)
    with col_a:
        by_season = data["loss_by_season"]
        if not by_season.empty:
            st.pyplot(make_bar_chart(by_season, "Season", "Avg_Loss_Pct", "Average Loss % by Season", "Avg Loss %", "#2E7D32", 0))
    with col_b:
        by_comm = data["loss_by_commodity"]
        if not by_comm.empty:
            st.pyplot(make_bar_chart(by_comm, "Commodity", "Avg_Loss_Pct", "Average Loss % by Commodity", "Avg Loss %", "#558B2F", 0))

    col_c, col_d = st.columns(2)
    with col_c:
        by_cluster = data["loss_by_cluster"]
        if not by_cluster.empty:
            st.subheader("Cluster Food-Loss Summary")
            st.dataframe(by_cluster[["Cluster_ID", "Cluster_Name", "Trip_Count", "Avg_Loss_Pct", "Avg_Risk_Score", "Is_High_Loss_Cluster"]], use_container_width=True)
    with col_d:
        st.subheader("Top 10 Highest-Risk Routes")
        if not routes.empty:
            st.dataframe(routes[["Route_ID", "Source", "Destination", "Avg_Risk_Score", "Route_Risk_Band", "Avg_Loss_Pct", "Total_Lost_KG"]].head(10), use_container_width=True)


def page_2_data_explorer_quality(data: dict) -> None:
    """Page 2: Filterable trip explorer, quality gate metrics, quarantined rows, and CSV upload."""
    st.header("2. Data Explorer & Quality Gate (E1)")
    trips = data["trips"]
    q_sum = data["quality_summary"]
    quarantined = data["quarantined"]
    render_provenance_badge(trips)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Input Rows", f"{q_sum.get('total_input_rows', len(trips)):,}")
    c2.metric("Clean Rows", f"{q_sum.get('clean_rows', len(trips)):,}")
    c3.metric("Quarantined Rows", f"{q_sum.get('quarantined_rows', len(quarantined)):,}")
    c4.metric("Pass Rate", f"{q_sum.get('pass_rate_pct', 100.0):.2f}%")

    st.subheader("Upload Real Trip CSV (Saved to data/raw/uploads/)")
    sample_template = data["paths"]["sample"] / "actual_trip_upload_template.csv"
    if sample_template.is_file():
        st.download_button(
            "Download Actual Trip CSV Template",
            data=sample_template.read_bytes(),
            file_name="actual_trip_upload_template.csv",
            mime="text/csv",
        )

    uploaded = st.file_uploader("Upload trip CSV matching template schema", type=["csv"])
    if uploaded is not None:
        dest_path: Path = data["paths"]["uploads"] / uploaded.name
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        dest_path.write_bytes(uploaded.getvalue())
        ok, errs = validate_uploaded_trips_csv(dest_path)
        if ok:
            st.success(f"Validated & saved `{uploaded.name}` to `{dest_path}`. Run the offline Spark pipeline to re-process all phases.")
        else:
            dest_path.unlink(missing_ok=True)
            st.error(f"Upload rejected: {'; '.join(errs)}")

    st.subheader("Quarantined Records")
    if quarantined.empty:
        st.success("0 quarantined rows in the current pipeline run.")
    else:
        st.dataframe(quarantined, use_container_width=True)

    st.subheader("Cleaned Trip Records Explorer")
    f1, f2, f3, f4 = st.columns(4)
    sel_rec = f1.multiselect("Record Type", sorted(trips["Record_Type"].dropna().unique()), default=sorted(trips["Record_Type"].dropna().unique()))
    sel_comm = f2.multiselect("Commodity", sorted(trips["Commodity"].dropna().unique()), default=sorted(trips["Commodity"].dropna().unique()))
    sel_band = f3.multiselect("Risk Band", ["Low", "Medium", "High", "Critical"], default=["Low", "Medium", "High", "Critical"])
    max_rows = f4.slider("Max rows to preview", 50, 1000, 200, 50)

    filtered = trips[
        trips["Record_Type"].isin(sel_rec)
        & trips["Commodity"].isin(sel_comm)
        & trips["Risk_Band"].isin(sel_band)
    ]
    st.caption(f"Showing {min(len(filtered), max_rows):,} of {len(filtered):,} matching trips.")
    st.dataframe(
        filtered[["Trip_ID", "Route_ID", "Source", "Destination", "Commodity", "Temperature", "Duration_Hours",
                  "Storage_Type", "Quantity_KG", "Food_Loss_Percentage", "Risk_Score", "Risk_Band", "Record_Type", "Quality_Flags"]].head(max_rows),
        use_container_width=True,
    )


def page_3_commodity(data: dict) -> None:
    """Page 3: Commodity profiles (I4), temperature/storage rules, and FAO reference ranges."""
    st.header("3. Commodity Profiles & FAO Reference Ranges (I4)")
    render_provenance_badge(data["trips"], "FAO ranges are study references ONLY, never measured trip loss")

    comm_cfg = data["commodities_cfg"]
    st.caption(comm_cfg.get("validation_note", ""))

    rule_rows = []
    for key, r in comm_cfg["commodities"].items():
        rule_rows.append({
            "Rule_Key": key,
            "Display_Name": r["display_name"],
            "Safe_Temp_C": f"{r['tmin_c']} to {r['tmax_c']} C",
            "Chilling_Limit_C": r["chilling_limit_c"],
            "Target_Humidity": r["target_humidity_pct"],
            "Preferred_Storage": r["preferred_storage"],
            "Q10": r["q10"],
            "Ref_Shelf_Life_Hrs": r["ref_shelf_life_hours"],
            "Placeholder": r["is_placeholder"],
            "Source": r["source"],
        })
    st.subheader("Configured Commodity Handling Rules (Cold-Stored & Ambient Onion Separate)")
    st.dataframe(pd.DataFrame(rule_rows), use_container_width=True)

    c1, c2 = st.columns(2)
    by_comm = data["loss_by_commodity"]
    with c1:
        if not by_comm.empty:
            st.pyplot(make_bar_chart(by_comm, "Commodity", "Avg_Loss_Pct", "Observed/Synthetic Avg Loss % by Commodity", "Avg Loss %", "#2E7D32", 0))
    with c2:
        if not by_comm.empty:
            st.pyplot(make_bar_chart(by_comm, "Commodity", "Avg_Risk_Score", "Average Risk Score by Commodity", "Avg Risk Score", "#D84315", 0))

    st.subheader("FAO Food Loss & Waste Database Reference Ranges (Reference Context Only)")
    fao = data["fao_ranges"]
    if not fao.empty:
        scope = st.radio("FAO Reference Scope", ["All", "India", "Global"], horizontal=True)
        fao_view = fao if scope == "All" else fao[fao["Scope"] == scope]
        st.dataframe(fao_view, use_container_width=True)


def page_4_route_profiles(data: dict) -> None:
    """Page 4: Route profiles across 150 corridors with filtering and risk-loss comparison."""
    st.header("4. Supply Route Profiles")
    routes = data["route_profiles"]
    render_provenance_badge(data["trips"], "150 Supply Routes")

    if routes.empty:
        st.warning("Route profiles unavailable.")
        return

    c1, c2, c3 = st.columns(3)
    sources = sorted(routes["Source"].dropna().unique())
    sel_src = c1.multiselect("Filter by Source", sources, default=sources)
    sel_bands = c2.multiselect("Route Risk Band", ["Low", "Medium", "High", "Critical"], default=["Low", "Medium", "High", "Critical"])
    min_trips = c3.slider("Minimum Trips on Route", 1, int(routes["Total_Trips"].max()), 1)

    view = routes[
        routes["Source"].isin(sel_src)
        & routes["Route_Risk_Band"].isin(sel_bands)
        & (routes["Total_Trips"] >= min_trips)
    ]

    fig, ax = plt.subplots(figsize=(8.5, 4.0))
    colors = view["Route_Risk_Band"].map({"Low": "#2E7D32", "Medium": "#F9A825", "High": "#EF6C00", "Critical": "#C62828"}).fillna("#546E7A")
    ax.scatter(view["Avg_Risk_Score"], view["Avg_Loss_Pct"], c=colors, s=view["Total_Trips"] * 0.9, alpha=0.78, edgecolors="#1B3A24")
    ax.set_xlabel("Route Average Risk Score (0-100)")
    ax.set_ylabel("Route Average Food Loss %")
    ax.set_title("Route Risk Score vs. Average Loss % (Bubble size = Trip Count)")
    ax.grid(True, linestyle="--", alpha=0.35)
    fig.tight_layout()
    st.pyplot(fig)

    st.dataframe(view, use_container_width=True)


def page_5_machine_learning(data: dict) -> None:
    """Page 5: Spark MLlib K-Means (k=2..10, Elbow/Silhouette) + FP-Growth rules + ALS note."""
    st.header("5. Spark MLlib: K-Means & FP-Growth")
    km_sum = data["kmeans_summary"]
    k_sel = data["k_selection"]
    c_prof = data["cluster_profiles"]
    fpg_rules = data["fpg_rules"]
    fpg_sum = data["fpg_summary"]
    als = data["als_status"]

    render_provenance_badge(data["trips"], "Risk Score strictly excluded from K-Means inputs")

    st.subheader(f"K-Means Clustering (Chosen k = {km_sum.get('chosen_k', '-')})")
    st.info(km_sum.get("selection_reason", ""))

    if not k_sel.empty:
        col1, col2 = st.columns(2)
        with col1:
            fig1, ax1 = plt.subplots(figsize=(6, 3.6))
            ax1.plot(k_sel["k"], k_sel["wssse"], marker="o", color="#2E7D32", linewidth=2)
            ax1.set_title("Elbow Method (WSSSE vs k)")
            ax1.set_xlabel("k")
            ax1.set_ylabel("WSSSE (Training Cost)")
            ax1.grid(True, linestyle="--", alpha=0.35)
            fig1.tight_layout()
            st.pyplot(fig1)
        with col2:
            fig2, ax2 = plt.subplots(figsize=(6, 3.6))
            ax2.plot(k_sel["k"], k_sel["silhouette"], marker="s", color="#EF6C00", linewidth=2)
            ax2.set_title("Silhouette Score vs k")
            ax2.set_xlabel("k")
            ax2.set_ylabel("Silhouette Score")
            ax2.grid(True, linestyle="--", alpha=0.35)
            fig2.tight_layout()
            st.pyplot(fig2)

    st.subheader("Cluster Profiles (Named from Feature Averages; High-Loss Defined by Avg Loss)")
    if not c_prof.empty:
        st.dataframe(c_prof, use_container_width=True)

    st.subheader(f"FP-Growth Association Rules (Consequent: loss=high, Lift > 1) — {len(fpg_rules)} Rules")
    st.warning(fpg_sum.get("provenance_warning", "Patterns from synthetic data partly reflect generator rules."))
    if not fpg_rules.empty:
        c_s, c_l = st.columns(2)
        min_lift = c_s.slider("Minimum Lift", 1.0, float(fpg_rules["lift"].max()), 1.2, 0.05)
        comm_filter = c_l.selectbox("Filter by Commodity Item", ["All", "tomato", "mango", "banana", "onion", "potato", "other"])
        r_view = fpg_rules[fpg_rules["lift"] >= min_lift]
        if comm_filter != "All":
            r_view = r_view[r_view["antecedent_str"].str.contains(f"commodity={comm_filter}", na=False)]
        st.dataframe(r_view[["antecedent_str", "consequent_str", "support", "confidence", "lift"]], use_container_width=True)

    st.subheader("ALS Collaborative Filtering Status")
    st.write(als.get("reason", "ALS status unavailable."))


def page_6_recommendations(data: dict) -> None:
    """Page 6: Route-specific explainable recommendations (I2, I7)."""
    st.header("6. Explainable Route-Specific Recommendations (I2, I7)")
    recs = data["recommendations"]
    render_provenance_badge(data["trips"], "Never claims route-optimal without alternative-route data")

    if recs.empty:
        st.warning("No recommendations found.")
        return

    c1, c2, c3 = st.columns(3)
    sel_comm = c1.multiselect("Commodity", sorted(recs["Commodity"].unique()), default=sorted(recs["Commodity"].unique()))
    sel_int = c2.multiselect("Intervention Type", sorted(recs["Intervention_Type"].unique()), default=sorted(recs["Intervention_Type"].unique()))
    only_high_cluster = c3.checkbox("High-Loss Cluster Only", value=False)

    view = recs[recs["Commodity"].isin(sel_comm) & recs["Intervention_Type"].isin(sel_int)]
    if only_high_cluster:
        view = view[view["Is_High_Loss_Cluster"] == True]

    st.caption(f"Showing {len(view)} recommendations sorted by Current Risk Score & Economic Loss.")
    for _, row in view.head(15).iterrows():
        with st.expander(
            f"{row['Route_ID']} ({row['Source']} -> {row['Destination']}) | {row['Commodity'].title()} | "
            f"Risk {row['Current_Risk_Score']} -> {row['Recommended_Risk_Score']} ({row['Intervention_Type']})"
        ):
            st.markdown(f"**Problem:** {row['Problem']}")
            st.markdown(f"**Features:** {row['Features']}")
            st.markdown(f"**Pattern (FP-Growth):** {row['Pattern']}")
            st.markdown(f"**Reason:** {row['Reason']}")
            st.markdown(f"**Expected Improvement (Simulated):** {row['Expected_Improvement']}")
            st.caption(f"Provenance: {row['Data_Provenance']} | {row['Alternative_Route_Note']}")


def page_7_what_if(data: dict) -> None:
    """Page 7: Interactive What-If Simulator (I3) & Existing vs Recommended Comparison (E9)."""
    st.header("7. What-If Simulator & Condition Comparison (I3, E9)")
    st.caption("Label: SIMULATED COMPARISON — risk reduction is NEVER presented as measured or guaranteed food saved.")

    recs = data["recommendations"]
    preset_options = ["Custom Manual Entry"] + (
        [f"{r['Route_ID']} | {r['Commodity']} ({r['Source']}->{r['Destination']})" for _, r in recs.head(60).iterrows()]
        if not recs.empty else []
    )
    selected_preset = st.selectbox("Load Route-Commodity Baseline (Optional)", preset_options)

    def_comm, def_temp, def_dur, def_dist, def_stor, def_hist = "tomato", 25.0, 10.0, 400.0, "open", 15.0
    def_sim_temp, def_sim_dur, def_sim_stor = 13.0, 6.0, "insulated"
    hist_loss_pct, hist_lost_kg, hist_lost_val = None, None, None

    if selected_preset != "Custom Manual Entry" and not recs.empty:
        rid, rest = selected_preset.split(" | ", 1)
        comm_name = rest.split(" (", 1)[0]
        match = recs[(recs["Route_ID"] == rid) & (recs["Commodity"] == comm_name)].iloc[0]
        trips_sub = data["trips"][(data["trips"]["Route_ID"] == rid) & (data["trips"]["Commodity"] == comm_name)]
        def_comm = str(match["Commodity"])
        def_temp = float(trips_sub["Temperature"].mean()) if not trips_sub.empty else 25.0
        def_dur = float(trips_sub["Duration_Hours"].mean()) if not trips_sub.empty else 10.0
        def_dist = float(trips_sub["Distance_KM"].mean()) if not trips_sub.empty else 400.0
        def_stor = str(match["Dominant_Storage"])
        def_hist = float(match["Avg_Loss_Pct"])
        def_sim_temp = float(match["Recommended_Temp_C"])
        def_sim_dur = float(match["Recommended_Duration_Hours"])
        def_sim_stor = str(match["Recommended_Storage"])
        hist_loss_pct = float(match["Avg_Loss_Pct"])
        hist_lost_kg = float(match["Total_Lost_KG"])
        hist_lost_val = float(match["Total_Lost_Value_INR"])

    comms = ["tomato", "mango", "banana", "onion", "potato", "other"]
    stors = ["refrigerated", "insulated", "ventilated", "open"]

    col_e, col_s = st.columns(2)
    with col_e:
        st.subheader("Existing Conditions")
        ex_comm = st.selectbox("Commodity", comms, index=comms.index(def_comm) if def_comm in comms else 0)
        onion_mode = st.radio("Onion Rule Mode", ["cold_stored", "ambient"], horizontal=True) if ex_comm == "onion" else "cold_stored"
        ex_temp = st.number_input("Existing Temp (C)", -10.0, 50.0, float(round(def_temp, 1)), 0.5)
        ex_dur = st.number_input("Existing Duration (Hours)", 1.0, 120.0, float(round(def_dur, 1)), 0.5)
        ex_dist = st.number_input("Distance (KM)", 10.0, 3000.0, float(round(def_dist, 1)), 10.0)
        ex_stor = st.selectbox("Existing Storage", stors, index=stors.index(def_stor) if def_stor in stors else 3)
        hist_pct = st.number_input("Earlier Route Loss % (sH)", 0.0, 60.0, float(round(def_hist, 1)), 1.0)

    with col_s:
        st.subheader("Simulated / Recommended Conditions")
        sim_comm = st.selectbox("Simulated Commodity", comms, index=comms.index(ex_comm))
        sim_temp = st.number_input("Simulated Temp (C)", -10.0, 50.0, float(round(def_sim_temp, 1)), 0.5)
        sim_dur = st.number_input("Simulated Duration (Hours)", 1.0, 120.0, float(round(def_sim_dur, 1)), 0.5)
        sim_dist = st.number_input("Simulated Distance (KM)", 10.0, 3000.0, float(round(def_dist, 1)), 10.0)
        sim_stor = st.selectbox("Simulated Storage", stors, index=stors.index(def_sim_stor) if def_sim_stor in stors else 1)

    res = simulate_what_if(
        commodity=ex_comm,
        existing_temp_c=ex_temp,
        existing_duration_hours=ex_dur,
        existing_distance_km=ex_dist,
        existing_storage=ex_stor,
        sim_temp_c=sim_temp,
        sim_duration_hours=sim_dur,
        sim_distance_km=sim_dist,
        sim_storage=sim_stor,
        earlier_avg_loss_pct=hist_pct,
        sim_commodity=sim_comm,
        historical_avg_loss_pct=hist_loss_pct,
        historical_lost_kg=hist_lost_kg,
        historical_lost_value_inr=hist_lost_val,
        onion_mode=onion_mode,
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Existing Risk (Simulated)", f"{res['existing']['risk_score']} ({res['existing']['risk_band']})")
    m2.metric("Recommended Risk (Simulated)", f"{res['simulated']['risk_score']} ({res['simulated']['risk_band']})", delta=f"{-res['risk_score_difference']:+.2f}")
    m3.metric("Degree-Hours Change", f"{res['simulated']['degree_hours']:.1f} C·h", delta=f"{-res['degree_hours_difference']:+.1f}")
    m4.metric("Shelf-Life Used % Change", f"{res['simulated']['shelf_life_used_pct']:.2f}%", delta=f"{-res['shelf_life_used_pct_difference']:+.2f}%")

    if hist_loss_pct is not None:
        st.info(
            f"Historical Impact Under Existing Route Conditions: Avg Loss {hist_loss_pct:.2f}%, "
            f"Lost {hist_lost_kg:,.1f} kg (Est. Rs. {hist_lost_val:,.0f})."
        )
    st.warning(res["comparison_disclaimer"])
