"""Pages 1 to 7 of the upgraded Food-Loss Supply Route Dashboard."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from dashboard.data_loader import (
    make_bar_chart,
    make_line_chart,
    render_page_header,
    show_no_data,
)
from src.analytics_and_simulation import simulate_what_if_three_way
from src.data_ingestion import validate_uploaded_trips_csv


def trigger_pipeline_rerun(button_key: str, label: str = "🚀 Run pipeline") -> None:
    """Render a button that reruns the offline Spark pipeline (Phases 2-9) on demand."""
    if st.button(label, key=button_key, type="primary"):
        from src.run_all import run_all_phases

        with st.spinner("Running full Spark MLlib pipeline (Phases 2-9)... Please wait ~1-2 minutes."):
            try:
                summary = run_all_phases()
                st.cache_data.clear()
                st.session_state["pipeline_run_msg"] = (
                    f"Pipeline succeeded in {summary['total_duration_seconds']}s — "
                    f"{summary['clean_rows']:,} clean trips, {summary['quarantined_rows']} quarantined, "
                    f"k={summary['kmeans_chosen_k']}, {summary['fpgrowth_high_loss_rules']} FP-Growth rules."
                )
                st.rerun()
            except Exception as exc:
                st.error(f"Pipeline run failed: {exc}")


def page_1_overview(data: dict) -> None:
    """Page 1: KPIs, monthly trend, commodity loss, risk distribution, and top routes."""
    trips = data["trips"]
    routes = data["route_profiles"]
    q_sum = data["quality_summary"]
    risk_sum = data["risk_summary"]

    render_page_header(
        "🏠 1. Supply Route Food-Loss Overview",
        "High-level snapshot of trips, route risk, spoilage volume, economic exposure, and data provenance for SDG 2 (Zero Hunger).",
        trips,
        "Offline Spark MLlib Outputs",
    )

    if trips.empty:
        show_no_data("No scored trip records found. Click 'Run pipeline' in the sidebar.")
        return

    total_records = len(trips)
    total_routes = len(routes)
    avg_loss = float(trips["Food_Loss_Percentage"].mean())
    high_crit_routes = int(routes["Route_Risk_Band"].isin(["High", "Critical"]).sum()) if not routes.empty else 0
    total_lost_kg = float(trips["Lost_KG"].sum())
    total_lost_val = float(trips["Lost_Value_INR"].fillna(0.0).sum())
    actual_cnt = int(q_sum.get("actual_count", 0))
    synth_cnt = int(q_sum.get("synthetic_count", total_records))
    ratio = q_sum.get("actual_to_synthetic_ratio", 0.0)
    avg_conf = float(risk_sum.get("avg_trip_confidence_score", trips["Confidence_Score"].mean()))

    r1 = st.columns(4)
    r1[0].metric("Clean Trips", f"{total_records:,}")
    r1[1].metric("Routes Profiled", f"{total_routes:,}")
    r1[2].metric("Avg Food Loss %", f"{avg_loss:.2f}%")
    r1[3].metric("High & Critical Routes", f"{high_crit_routes} / {total_routes}")

    r2 = st.columns(4)
    r2[0].metric("Total Lost Produce", f"{total_lost_kg:,.0f} kg")
    r2[1].metric("Est. Economic Loss", f"Rs. {total_lost_val:,.0f}")
    r2[2].metric("Actual : Synthetic Ratio", f"{actual_cnt} : {synth_cnt} ({ratio})")
    r2[3].metric("Avg Data Confidence", f"{avg_conf:.1f} / 100")

    st.info(
        "Provenance Notice: Synthetic records are generated for pipeline demonstration (seed=42) "
        "and are NOT measured field losses. Upload real CSVs on Page 2 and click 'Run pipeline'."
    )

    c_a, c_b, c_c = st.columns(3)
    with c_a:
        by_month = data["loss_by_month"]
        if not by_month.empty:
            st.pyplot(make_line_chart(by_month, "Year_Month", "Avg_Loss_Pct", "Monthly Avg Food Loss % Trend", "Avg Loss %", "#2E7D32", 45))
        else:
            show_no_data("Monthly trend table missing.")
    with c_b:
        by_comm = data["loss_by_commodity"]
        if not by_comm.empty:
            st.pyplot(make_bar_chart(by_comm, "Commodity", "Avg_Loss_Pct", "Average Loss % by Commodity", "Avg Loss %", "#388E3C", 15))
        else:
            show_no_data("Commodity summary missing.")
    with c_c:
        band_order = ["Low", "Medium", "High", "Critical"]
        band_counts = trips["Risk_Band"].value_counts().reindex(band_order, fill_value=0).reset_index()
        band_counts.columns = ["Risk_Band", "Trips"]
        st.pyplot(make_bar_chart(band_counts, "Risk_Band", "Trips", "Trip Risk Band Distribution", "Trip Count", "#2E7D32", 0))

    col_t1, col_t2 = st.columns(2)
    with col_t1:
        st.subheader("Top 10 Highest-Risk Routes")
        if not routes.empty:
            st.dataframe(routes[["Route_ID", "Source", "Destination", "Avg_Risk_Score", "Route_Risk_Band", "Avg_Loss_Pct", "Total_Lost_KG"]].head(10), use_container_width=True)
        else:
            show_no_data("Route profiles unavailable.")
    with col_t2:
        st.subheader("Cluster Food-Loss Summary")
        by_cluster = data["loss_by_cluster"]
        if not by_cluster.empty:
            st.dataframe(by_cluster[["Cluster_ID", "Cluster_Name", "Trip_Count", "Avg_Loss_Pct", "Avg_Risk_Score", "Is_High_Loss_Cluster"]], use_container_width=True)
        else:
            show_no_data("Cluster summary unavailable.")


def page_2_data_explorer_quality(data: dict) -> None:
    """Page 2: CSV upload, pipeline runner, search/filter, quality gate rule counts, and quarantine view."""
    trips = data["trips"]
    q_sum = data["quality_summary"]
    quarantined = data["quarantined"]

    render_page_header(
        "🧪 2. Data Explorer & Quality Gate (E1)",
        "Upload actual CSV trip logs, trigger the offline Spark pipeline, inspect quarantined rows by rule, and search or filter clean trips.",
        trips,
        f"Actual:Synthetic = {q_sum.get('actual_to_synthetic_ratio', 0.0)}",
    )

    # Upload + Pipeline rerun controls
    u_col1, u_col2 = st.columns([2, 1])
    with u_col1:
        st.subheader("Upload Real Trip CSV (Saved to data/raw/uploads/)")
        sample_template = data["paths"]["sample"] / "actual_trip_upload_template.csv"
        if sample_template.is_file():
            st.download_button(
                "Download Actual Trip CSV Template",
                data=sample_template.read_bytes(),
                file_name="actual_trip_upload_template.csv",
                mime="text/csv",
                key="p2_dl_template",
            )
        uploaded = st.file_uploader("Upload trip CSV matching template schema", type=["csv"], key="p2_uploader")
        if uploaded is not None:
            dest_path: Path = data["paths"]["uploads"] / uploaded.name
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            dest_path.write_bytes(uploaded.getvalue())
            ok, errs = validate_uploaded_trips_csv(dest_path)
            if ok:
                st.success(f"Validated & saved `{uploaded.name}` to `{dest_path}`. Click 'Run pipeline' to re-process.")
            else:
                dest_path.unlink(missing_ok=True)
                st.error(f"Upload rejected: {'; '.join(errs)}")
    with u_col2:
        st.subheader("Re-Run Spark Pipeline")
        st.caption("Run Phases 2–9 after uploading a CSV or editing config files.")
        trigger_pipeline_rerun("p2_run_pipeline")

    if trips.empty and not q_sum:
        show_no_data("Pipeline outputs missing. Click 'Run pipeline'.")
        return

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Input Rows", f"{q_sum.get('total_input_rows', len(trips)):,}")
    c2.metric("Clean Rows", f"{q_sum.get('clean_rows', len(trips)):,}")
    c3.metric("Quarantined Rows", f"{q_sum.get('quarantined_rows', len(quarantined)):,}")
    c4.metric("Pass Rate", f"{q_sum.get('pass_rate_pct', 100.0):.2f}%")
    c5.metric("Actual : Synthetic", f"{q_sum.get('actual_count', 0)} : {q_sum.get('synthetic_count', len(trips))}")

    rule_counts = q_sum.get("rule_counts", {})
    if rule_counts:
        st.subheader("Quality Gate Checks (Rule-by-Rule Failure Counts)")
        rc_df = pd.DataFrame([{"Quality_Rule": k, "Failed_Rows": v} for k, v in rule_counts.items()])
        ch_col, tb_col = st.columns([1.2, 1])
        with ch_col:
            if rc_df["Failed_Rows"].sum() > 0:
                st.pyplot(make_bar_chart(rc_df[rc_df["Failed_Rows"] > 0], "Quality_Rule", "Failed_Rows", "Quarantined Rows by Quality Rule", "Rows", "#C62828", 25))
            else:
                st.success("All 13 quality checks passed with 0 failures.")
        with tb_col:
            st.dataframe(rc_df, use_container_width=True, height=260)

    st.subheader("Quarantined Records")
    if quarantined.empty:
        show_no_data("0 quarantined rows in the current pipeline run.")
    else:
        st.dataframe(quarantined, use_container_width=True)

    st.subheader("Search & Filter Cleaned Trip Records")
    if trips.empty:
        show_no_data("No clean trips available.")
        return

    s_col, f1, f2, f3, f4 = st.columns([1.5, 1, 1, 1, 1])
    search_txt = s_col.text_input("Search Trip_ID / Route_ID / City", "", key="p2_search").strip().lower()
    sel_rec = f1.multiselect("Record Type", sorted(trips["Record_Type"].dropna().unique()), default=sorted(trips["Record_Type"].dropna().unique()), key="p2_rec")
    sel_comm = f2.multiselect("Commodity", sorted(trips["Commodity"].dropna().unique()), default=sorted(trips["Commodity"].dropna().unique()), key="p2_comm")
    sel_band = f3.multiselect("Risk Band", ["Low", "Medium", "High", "Critical"], default=["Low", "Medium", "High", "Critical"], key="p2_band")
    max_rows = f4.slider("Max rows preview", 50, 1000, 200, 50, key="p2_maxrows")

    filtered = trips[
        trips["Record_Type"].isin(sel_rec)
        & trips["Commodity"].isin(sel_comm)
        & trips["Risk_Band"].isin(sel_band)
    ]
    if search_txt:
        mask = (
            filtered["Trip_ID"].astype(str).str.lower().str.contains(search_txt, na=False)
            | filtered["Route_ID"].astype(str).str.lower().str.contains(search_txt, na=False)
            | filtered["Source"].astype(str).str.lower().str.contains(search_txt, na=False)
            | filtered["Destination"].astype(str).str.lower().str.contains(search_txt, na=False)
        )
        filtered = filtered[mask]

    if filtered.empty:
        show_no_data("No cleaned trips match your search and filter criteria.")
    else:
        st.caption(f"Showing {min(len(filtered), max_rows):,} of {len(filtered):,} matching trips.")
        st.dataframe(
            filtered[["Trip_ID", "Route_ID", "Source", "Destination", "Commodity", "Temperature", "Duration_Hours",
                      "Storage_Type", "Quantity_KG", "Food_Loss_Percentage", "Risk_Score", "Risk_Band", "Record_Type", "Quality_Flags"]].head(max_rows),
            use_container_width=True,
        )


def page_3_commodity(data: dict) -> None:
    """Page 3: Commodity profiles (I4), rules, risk/loss/shelf-life metrics, recommendations, and separate onion settings."""
    trips = data["trips"]
    comm_cfg = data["commodities_cfg"]
    recs = data["recommendations"]

    render_page_header(
        "🥬 3. Commodity Profiles & Handling Rules (I4)",
        "Compare temperature limits, storage rules, loss, risk distribution, shelf-life consumption, and recommendations across commodities (FAO ranges are reference context only).",
        trips,
        "Separate Cold-Stored vs. Ambient Onion Rules",
    )

    if trips.empty:
        show_no_data("No trip data loaded.")
        return

    f1, f2 = st.columns([1.2, 1.5])
    comm_opts = ["All Commodities", "tomato", "mango", "banana", "onion", "potato", "other"]
    sel_comm = f1.selectbox("Filter by Commodity", comm_opts, key="p3_comm_sel")
    with f2:
        cur_onion_mode = comm_cfg.get("onion_storage_mode_default", "cold_stored")
        new_onion_mode = st.radio(
            "Default Onion Handling Mode (requires 'Run pipeline' to re-score trips)",
            ["cold_stored", "ambient"],
            index=0 if cur_onion_mode == "cold_stored" else 1,
            horizontal=True,
            key="p3_onion_mode",
        )
        if new_onion_mode != cur_onion_mode:
            if st.button("Save Onion Setting to Config", key="p3_save_onion"):
                cfg_path = data["paths"]["root"] / "config" / "commodities_config.json"
                updated_cfg = dict(comm_cfg)
                updated_cfg["onion_storage_mode_default"] = new_onion_mode
                cfg_path.write_text(json.dumps(updated_cfg, indent=2), encoding="utf-8")
                st.cache_data.clear()
                st.success(f"Saved `onion_storage_mode_default = {new_onion_mode}`. Click 'Run pipeline' in sidebar to apply across trips.")

    view_trips = trips if sel_comm == "All Commodities" else trips[trips["Commodity"] == sel_comm]
    if view_trips.empty:
        show_no_data(f"No trips found for {sel_comm}.")
        return

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Matching Trips", f"{len(view_trips):,}")
    m2.metric("Avg Food Loss %", f"{view_trips['Food_Loss_Percentage'].mean():.2f}%")
    m3.metric("Avg Risk Score", f"{view_trips['Risk_Score'].mean():.2f}")
    m4.metric("Avg Shelf-Life Used %", f"{view_trips['Shelf_Life_Used_Pct'].mean():.2f}%")

    c1, c2 = st.columns(2)
    by_comm = data["loss_by_commodity"]
    with c1:
        if not by_comm.empty:
            st.pyplot(make_bar_chart(by_comm, "Commodity", "Avg_Loss_Pct", "Average Loss % by Commodity", "Avg Loss %", "#2E7D32", 10))
    with c2:
        band_order = ["Low", "Medium", "High", "Critical"]
        rc = view_trips["Risk_Band"].value_counts().reindex(band_order, fill_value=0).reset_index()
        rc.columns = ["Risk_Band", "Trips"]
        st.pyplot(make_bar_chart(rc, "Risk_Band", "Trips", f"Risk Distribution ({sel_comm})", "Trip Count", "#388E3C", 0))

    st.subheader("Configured Commodity Temperature, Storage & Q10 Shelf-Life Rules")
    st.caption(comm_cfg.get("validation_note", ""))
    rule_rows = []
    for key, r in comm_cfg["commodities"].items():
        if sel_comm == "All Commodities" or key == sel_comm or (sel_comm == "onion" and key.startswith("onion")):
            rule_rows.append({
                "Rule_Key": key,
                "Display_Name": r["display_name"],
                "Safe_Temp_C": f"{r['tmin_c']} to {r['tmax_c']} C",
                "Chilling_Limit_C": r["chilling_limit_c"],
                "Target_Humidity": r["target_humidity_pct"],
                "Preferred_Storage": r["preferred_storage"],
                "Q10": r["q10"],
                "Tref_C": r["tref_c"],
                "Ref_Shelf_Life_Hrs": r["ref_shelf_life_hours"],
                "Is_Placeholder": r["is_placeholder"],
                "Source": r["source"],
            })
    st.dataframe(pd.DataFrame(rule_rows), use_container_width=True)

    st.subheader(f"Top Recommendations ({sel_comm})")
    rec_view = recs if sel_comm == "All Commodities" else recs[recs["Commodity"] == sel_comm]
    if rec_view.empty:
        show_no_data(f"No recommendations for {sel_comm}.")
    else:
        st.dataframe(
            rec_view[["Route_ID", "Source", "Destination", "Commodity", "Intervention_Type", "Current_Risk_Score", "Recommended_Risk_Score", "Intervention"]].head(15),
            use_container_width=True,
        )

    st.subheader("FAO Food Loss & Waste Database Reference Ranges (Context Only)")
    fao = data["fao_ranges"]
    if not fao.empty:
        scope = st.radio("FAO Reference Scope", ["All", "India", "Global"], horizontal=True, key="p3_fao_scope")
        fao_view = fao if scope == "All" else fao[fao["Scope"] == scope]
        if sel_comm != "All Commodities":
            fao_view = fao_view[fao_view["Commodity_Group"] == sel_comm]
        if fao_view.empty:
            show_no_data("No matching FAO reference rows.")
        else:
            st.dataframe(fao_view, use_container_width=True)
    else:
        show_no_data("FAO reference table missing.")


def page_4_route_profiles(data: dict) -> None:
    """Page 4: Filterable route-commodity profiles showing all required route fields and cluster assignments."""
    rc = data["rc_clustered"]
    recs = data["recommendations"]
    routes = data["route_profiles"]

    render_page_header(
        "🛣️ 4. Supply Route Profiles",
        "Inspect every corridor-commodity pair with distance, temperature, duration, dominant storage, loss, risk score, and Spark MLlib cluster.",
        data["trips"],
        f"{len(routes)} Corridors | {len(rc)} Route-Commodity Profiles",
    )

    if rc.empty:
        show_no_data("Route-commodity profiles unavailable. Run pipeline first.")
        return

    merged = rc.copy()
    if not recs.empty:
        risk_cols = recs[["Route_ID", "Commodity", "Dominant_Storage", "Current_Risk_Score", "Data_Provenance"]].drop_duplicates(["Route_ID", "Commodity"])
        merged = merged.merge(risk_cols, on=["Route_ID", "Commodity"], how="left")
    else:
        merged["Dominant_Storage"] = merged.get("Sample_Storage_Type", "unknown")
        merged["Current_Risk_Score"] = 0.0
        merged["Data_Provenance"] = "Synthetic"

    f1, f2, f3, f4 = st.columns(4)
    sel_src = f1.multiselect("Source", sorted(merged["Source"].dropna().unique()), default=sorted(merged["Source"].dropna().unique()), key="p4_src")
    sel_comm = f2.multiselect("Commodity", sorted(merged["Commodity"].dropna().unique()), default=sorted(merged["Commodity"].dropna().unique()), key="p4_comm")
    sel_stor = f3.multiselect("Dominant Storage", sorted(merged["Dominant_Storage"].dropna().unique()), default=sorted(merged["Dominant_Storage"].dropna().unique()), key="p4_stor")
    sel_clus = f4.multiselect("Cluster", sorted(merged["Cluster_Name"].dropna().unique()), default=sorted(merged["Cluster_Name"].dropna().unique()), key="p4_clus")

    view = merged[
        merged["Source"].isin(sel_src)
        & merged["Commodity"].isin(sel_comm)
        & merged["Dominant_Storage"].isin(sel_stor)
        & merged["Cluster_Name"].isin(sel_clus)
    ].sort_values("Current_Risk_Score", ascending=False)

    if view.empty:
        show_no_data("No routes match the selected filters.")
        return

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Matching Route-Commodities", f"{len(view):,}")
    m2.metric("Unique Corridors", f"{view['Route_ID'].nunique():,}")
    m3.metric("Avg Food Loss %", f"{view['Avg_Loss_Pct'].mean():.2f}%")
    m4.metric("Avg Risk Score", f"{view['Current_Risk_Score'].mean():.2f}")

    # Quick Route selector summary
    sel_label = st.selectbox(
        "Inspect Selected Corridor-Commodity",
        [f"{r['Route_ID']} | {r['Commodity']} ({r['Source']} -> {r['Destination']})" for _, r in view.iterrows()],
        key="p4_select_one",
    )
    rid_sel, rest_sel = sel_label.split(" | ", 1)
    comm_sel = rest_sel.split(" (", 1)[0]
    chosen = view[(view["Route_ID"] == rid_sel) & (view["Commodity"] == comm_sel)].iloc[0]
    st.info(
        f"**Selected:** {chosen['Route_ID']} ({chosen['Source']} -> {chosen['Destination']}) | "
        f"Commodity: **{chosen['Commodity']}** | Distance: **{chosen['Avg_Distance_KM']} km** | "
        f"Temp: **{chosen['Avg_Temperature_C']} C** | Duration: **{chosen['Avg_Duration_Hours']} h** | "
        f"Storage: **{chosen['Dominant_Storage']}** | Loss: **{chosen['Avg_Loss_Pct']}%** | "
        f"Risk: **{chosen['Current_Risk_Score']}** | Cluster: **{chosen['Cluster_Name']}**"
    )

    fig, ax = plt.subplots(figsize=(8.8, 3.8))
    colors = view["Is_High_Loss_Cluster"].map({True: "#C62828", False: "#2E7D32"}).fillna("#546E7A")
    ax.scatter(view["Current_Risk_Score"], view["Avg_Loss_Pct"], c=colors, s=view["Trip_Count"] * 3.0, alpha=0.72, edgecolors="#1B3A24")
    ax.set_xlabel("Risk Score (0-100)")
    ax.set_ylabel("Average Food Loss %")
    ax.set_title("Route-Commodity Risk Score vs. Average Loss % (Red = High-Loss Cluster)")
    ax.grid(True, linestyle="--", alpha=0.35)
    fig.tight_layout()
    st.pyplot(fig)

    display_cols = [
        "Route_ID", "Source", "Destination", "Commodity", "Trip_Count",
        "Avg_Distance_KM", "Avg_Temperature_C", "Avg_Duration_Hours",
        "Dominant_Storage", "Avg_Loss_Pct", "Current_Risk_Score",
        "Cluster_Name", "Is_High_Loss_Cluster", "Data_Provenance",
    ]
    st.dataframe(view[display_cols], use_container_width=True)


def page_5_machine_learning(data: dict) -> None:
    """Page 5: Spark MLlib K-Means (k=2..10, Elbow/Silhouette) + FP-Growth rules + ALS status."""
    km_sum = data["kmeans_summary"]
    k_sel = data["k_selection"]
    c_prof = data["cluster_profiles"]
    fpg_rules = data["fpg_rules"]
    fpg_sum = data["fpg_summary"]
    als = data["als_status"]

    render_page_header(
        "⚙️ 5. Spark MLlib: K-Means Clustering & FP-Growth Pattern Mining",
        "Spark MLlib StringIndexer -> OneHotEncoder -> VectorAssembler -> StandardScaler -> KMeans (Risk Score excluded) and FP-Growth (consequent=loss=high, lift > 1).",
        data["trips"],
        f"Chosen k={km_sum.get('chosen_k', '-')}",
    )

    if c_prof.empty and fpg_rules.empty:
        show_no_data("ML outputs missing. Click 'Run pipeline'.")
        return

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Chosen K-Means k", str(km_sum.get("chosen_k", "-")))
    m2.metric("Silhouette Score", f"{km_sum.get('chosen_silhouette', 0):.4f}")
    m3.metric("FP-Growth Rules (lift>1)", f"{len(fpg_rules):,}")
    m4.metric("ALS Executed", "Yes" if als.get("als_executed") else "No (Skipped)")

    st.info(km_sum.get("selection_reason", ""))

    if not k_sel.empty:
        col1, col2 = st.columns(2)
        with col1:
            fig1, ax1 = plt.subplots(figsize=(6, 3.5))
            ax1.plot(k_sel["k"], k_sel["wssse"], marker="o", color="#2E7D32", linewidth=2)
            ax1.set_title("Elbow Method (WSSSE vs k)")
            ax1.set_xlabel("k")
            ax1.set_ylabel("WSSSE")
            ax1.grid(True, linestyle="--", alpha=0.35)
            fig1.tight_layout()
            st.pyplot(fig1)
        with col2:
            fig2, ax2 = plt.subplots(figsize=(6, 3.5))
            ax2.plot(k_sel["k"], k_sel["silhouette"], marker="s", color="#EF6C00", linewidth=2)
            ax2.set_title("Silhouette Score vs k")
            ax2.set_xlabel("k")
            ax2.set_ylabel("Silhouette")
            ax2.grid(True, linestyle="--", alpha=0.35)
            fig2.tight_layout()
            st.pyplot(fig2)

    st.subheader("Cluster Profiles (Named from Feature Averages; Risk Score Excluded)")
    if not c_prof.empty:
        st.dataframe(c_prof, use_container_width=True)
    else:
        show_no_data("Cluster profiles missing.")

    st.subheader(f"FP-Growth Association Rules (Consequent: loss=high, Lift > 1) — {len(fpg_rules)} Rules")
    st.warning(fpg_sum.get("provenance_warning", "Patterns from synthetic data partly reflect generator rules."))
    if not fpg_rules.empty:
        c_s, c_l = st.columns(2)
        max_lift = float(fpg_rules["lift"].max())
        min_lift = c_s.slider("Minimum Lift", 1.0, max_lift, min(1.2, max_lift), 0.05, key="p5_lift")
        comm_filter = c_l.selectbox("Filter by Commodity Item", ["All", "tomato", "mango", "banana", "onion", "potato", "other"], key="p5_comm")
        r_view = fpg_rules[fpg_rules["lift"] >= min_lift]
        if comm_filter != "All":
            r_view = r_view[r_view["antecedent_str"].str.contains(f"commodity={comm_filter}", na=False)]
        if r_view.empty:
            show_no_data("No FP-Growth rules match the selected filters.")
        else:
            st.dataframe(r_view[["antecedent_str", "consequent_str", "support", "confidence", "lift"]], use_container_width=True)
    else:
        show_no_data("No FP-Growth rules available.")

    st.subheader("ALS Collaborative Filtering Eligibility")
    st.write(als.get("reason", "ALS status unavailable."))


def page_6_recommendations(data: dict) -> None:
    """Page 6: Route-specific explainable recommendations (I2, I7) with explicit Problem, Features, Pattern, Explanation, Intervention, Expected Improvement, Historical Evidence."""
    recs = data["recommendations"]
    render_page_header(
        "💡 6. Explainable Route-Specific Recommendations (I2, I7)",
        "Actionable corridor interventions linking route telemetry, K-Means cluster membership, and FP-Growth high-loss rules. Never claims a route is optimal without alternative-route telemetry.",
        data["trips"],
        "Simulated Risk Improvements Only",
    )

    if recs.empty:
        show_no_data("No recommendations found. Click 'Run pipeline'.")
        return

    c1, c2, c3, c4 = st.columns([1, 1, 1, 0.9])
    sel_comm = c1.multiselect("Commodity", sorted(recs["Commodity"].unique()), default=sorted(recs["Commodity"].unique()), key="p6_comm")
    sel_int = c2.multiselect("Intervention Type", sorted(recs["Intervention_Type"].unique()), default=sorted(recs["Intervention_Type"].unique()), key="p6_int")
    search_r = c3.text_input("Search Route / City", "", key="p6_search").strip().lower()
    only_high_cluster = c4.checkbox("High-Loss Cluster Only", value=False, key="p6_high")

    view = recs[recs["Commodity"].isin(sel_comm) & recs["Intervention_Type"].isin(sel_int)]
    if only_high_cluster:
        view = view[view["Is_High_Loss_Cluster"] == True]
    if search_r:
        view = view[
            view["Route_ID"].astype(str).str.lower().str.contains(search_r, na=False)
            | view["Source"].astype(str).str.lower().str.contains(search_r, na=False)
            | view["Destination"].astype(str).str.lower().str.contains(search_r, na=False)
        ]

    if view.empty:
        show_no_data("No recommendations match your filters.")
        return

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Matching Recommendations", f"{len(view):,}")
    m2.metric("Avg Current Risk", f"{view['Current_Risk_Score'].mean():.1f}")
    m3.metric("Avg Risk Drop (Simulated)", f"-{view['Risk_Reduction_Points'].mean():.1f} pts")
    m4.metric("Exposure in View", f"Rs. {view['Total_Lost_Value_INR'].sum():,.0f}")

    show_n = st.slider("Cards to expand/browse", 5, min(50, len(view)), min(15, len(view)), 5, key="p6_limit")
    for _, row in view.head(show_n).iterrows():
        with st.expander(
            f"{row['Route_ID']} ({row['Source']} -> {row['Destination']}) | {row['Commodity'].title()} | "
            f"Risk {row['Current_Risk_Score']} -> {row['Recommended_Risk_Score']} ({row['Intervention_Type']})"
        ):
            st.markdown(f"**Problem:** {row['Problem']}")
            st.markdown(f"**Features:** {row['Features']}")
            st.markdown(f"**Pattern (FP-Growth):** {row['Pattern']}")
            st.markdown(f"**Explanation:** {row.get('Explanation', row['Reason'])}")
            st.markdown(f"**Intervention:** {row.get('Intervention', row['Intervention_Type'])}")
            st.markdown(f"**Expected Improvement (Simulated):** {row['Expected_Improvement']}")
            fallback_hist = f"Avg Loss {row['Avg_Loss_Pct']}% across {row['Trip_Count']} trips"
            st.markdown(f"**Historical Evidence:** {row.get('Historical_Evidence', fallback_hist)}")
            st.caption(f"Provenance: {row['Data_Provenance']} | {row['Alternative_Route_Note']}")


def page_7_what_if(data: dict) -> None:
    """Page 7: Interactive 3-state What-If Simulator (Existing vs. User-Simulated vs. Recommended) in plain Python."""
    recs = data["recommendations"]
    render_page_header(
        "🎛️ 7. What-If Simulator & 3-Way Comparison (I3, E9)",
        "Runs strictly in plain Python (no Spark). Compare Existing conditions, your custom User-Simulated changes, and the System Recommended target side by side. Lower risk is NOT food saved.",
        data["trips"],
        "Label: SIMULATED COMPARISON",
    )

    preset_options = ["Custom Manual Entry (Spec Benchmark)"] + (
        [f"{r['Route_ID']} | {r['Commodity']} ({r['Source']}->{r['Destination']})" for _, r in recs.iterrows()]
        if not recs.empty else []
    )
    selected_preset = st.selectbox("Load Route-Commodity Baseline (All Corridors Available)", preset_options, key="p7_preset")

    def_comm, def_temp, def_dur, def_dist, def_stor, def_hist = "tomato", 25.0, 10.0, 400.0, "open", 15.0
    rec_temp, rec_dur, rec_stor = 13.0, 6.0, "insulated"
    hist_loss_pct, hist_lost_kg, hist_lost_val = None, None, None

    if selected_preset != "Custom Manual Entry (Spec Benchmark)" and not recs.empty:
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
        rec_temp = float(match["Recommended_Temp_C"])
        rec_dur = float(match["Recommended_Duration_Hours"])
        rec_stor = str(match["Recommended_Storage"])
        hist_loss_pct = float(match["Avg_Loss_Pct"])
        hist_lost_kg = float(match["Total_Lost_KG"])
        hist_lost_val = float(match["Total_Lost_Value_INR"])

    comms = ["tomato", "mango", "banana", "onion", "potato", "other"]
    stors = ["refrigerated", "insulated", "ventilated", "open"]
    preset_slug = selected_preset.replace(" ", "_")

    col_e, col_u = st.columns(2)
    with col_e:
        st.subheader("1. Existing Conditions")
        ex_comm = st.selectbox("Existing Commodity", comms, index=comms.index(def_comm) if def_comm in comms else 0, key=f"p7_ex_comm_{preset_slug}")
        ex_temp = st.number_input("Existing Temp (C)", -10.0, 50.0, float(round(def_temp, 1)), 0.5, key=f"p7_ex_temp_{preset_slug}")
        ex_dur = st.number_input("Existing Duration (Hours)", 1.0, 120.0, float(round(def_dur, 1)), 0.5, key=f"p7_ex_dur_{preset_slug}")
        ex_dist = st.number_input("Existing Distance (KM)", 10.0, 3000.0, float(round(def_dist, 1)), 10.0, key=f"p7_ex_dist_{preset_slug}")
        ex_stor = st.selectbox("Existing Storage", stors, index=stors.index(def_stor) if def_stor in stors else 3, key=f"p7_ex_stor_{preset_slug}")
        hist_pct = st.number_input("Earlier Route Loss % (sH)", 0.0, 60.0, float(round(def_hist, 1)), 1.0, key=f"p7_ex_hist_{preset_slug}")

    with col_u:
        st.subheader("2. User-Simulated Conditions")
        sim_comm = st.selectbox("Simulated Commodity", comms, index=comms.index(ex_comm), key=f"p7_sim_comm_{preset_slug}")
        sim_temp = st.number_input("Simulated Temp (C)", -10.0, 50.0, float(round(rec_temp, 1)), 0.5, key=f"p7_sim_temp_{preset_slug}")
        sim_dur = st.number_input("Simulated Duration (Hours)", 1.0, 120.0, float(round(rec_dur, 1)), 0.5, key=f"p7_sim_dur_{preset_slug}")
        sim_dist = st.number_input("Simulated Distance (KM)", 10.0, 3000.0, float(round(ex_dist, 1)), 10.0, key=f"p7_sim_dist_{preset_slug}")
        sim_stor = st.selectbox("Simulated Storage", stors, index=stors.index(rec_stor) if rec_stor in stors else 1, key=f"p7_sim_stor_{preset_slug}")
        onion_mode = st.radio(
            "Onion Threshold Mode",
            ["cold_stored", "ambient"],
            horizontal=True,
            disabled=(ex_comm != "onion" and sim_comm != "onion"),
            key="p7_onion_mode",
        )

    res = simulate_what_if_three_way(
        commodity=ex_comm,
        existing_temp_c=ex_temp,
        existing_duration_hours=ex_dur,
        existing_distance_km=ex_dist,
        existing_storage=ex_stor,
        sim_temp_c=sim_temp,
        sim_duration_hours=sim_dur,
        sim_distance_km=sim_dist,
        sim_storage=sim_stor,
        rec_temp_c=rec_temp,
        rec_duration_hours=rec_dur,
        rec_distance_km=ex_dist,
        rec_storage=rec_stor,
        earlier_avg_loss_pct=hist_pct,
        sim_commodity=sim_comm,
        rec_commodity=ex_comm,
        historical_avg_loss_pct=hist_loss_pct,
        historical_lost_kg=hist_lost_kg,
        historical_lost_value_inr=hist_lost_val,
        onion_mode=onion_mode,
    )

    ex = res["existing"]
    us = res["simulated"]
    rc = res["recommended"]

    m1, m2, m3 = st.columns(3)
    m1.metric("Existing Risk (Simulated)", f"{ex['risk_score']} ({ex['risk_band']})")
    m2.metric("User-Simulated Risk", f"{us['risk_score']} ({us['risk_band']})", delta=f"{-res['risk_score_difference']:+.2f} pts")
    m3.metric("Recommended Risk", f"{rc['risk_score']} ({rc['risk_band']})", delta=f"{-res['rec_risk_score_difference']:+.2f} pts")

    cmp_table = pd.DataFrame([
        {
            "Scenario": "1. Existing Conditions",
            "Commodity": ex["commodity"],
            "Temp_C": ex_temp,
            "Duration_h": ex_dur,
            "Distance_km": ex_dist,
            "Storage": ex["storage_type"],
            "Risk_Score": ex["risk_score"],
            "Risk_Band": ex["risk_band"],
            "Degree_Hours": ex["degree_hours"],
            "Shelf_Life_Used_Pct": ex["shelf_life_used_pct"],
        },
        {
            "Scenario": "2. User-Simulated",
            "Commodity": us["commodity"],
            "Temp_C": sim_temp,
            "Duration_h": sim_dur,
            "Distance_km": sim_dist,
            "Storage": us["storage_type"],
            "Risk_Score": us["risk_score"],
            "Risk_Band": us["risk_band"],
            "Degree_Hours": us["degree_hours"],
            "Shelf_Life_Used_Pct": us["shelf_life_used_pct"],
        },
        {
            "Scenario": "3. System Recommended",
            "Commodity": rc["commodity"],
            "Temp_C": rec_temp,
            "Duration_h": rec_dur,
            "Distance_km": ex_dist,
            "Storage": rc["storage_type"],
            "Risk_Score": rc["risk_score"],
            "Risk_Band": rc["risk_band"],
            "Degree_Hours": rc["degree_hours"],
            "Shelf_Life_Used_Pct": rc["shelf_life_used_pct"],
        },
    ])
    st.dataframe(cmp_table, use_container_width=True)

    if hist_loss_pct is not None:
        st.info(
            f"Historical Loss Impact Under Existing Route Conditions: Avg Loss {hist_loss_pct:.2f}%, "
            f"Lost {hist_lost_kg:,.1f} kg (Est. Rs. {hist_lost_val:,.0f})."
        )
    st.warning(res["comparison_disclaimer"])
