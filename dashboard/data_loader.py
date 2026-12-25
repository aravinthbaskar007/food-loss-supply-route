"""Cached data loaders and chart helpers for the Streamlit dashboard.

Reads ONLY saved pipeline outputs (CSV/JSON) and never reruns Spark on page load.
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.feature_engineering import load_commodities_config
from src.risk_and_confidence import load_risk_config
from src.spark_session import load_project_config
from src.windows_hadoop import get_project_root


def get_paths() -> dict[str, Path]:
    """Return resolved project directories."""
    root = get_project_root()
    cfg = load_project_config(root / "config" / "project_config.json")
    return {
        "root": root,
        "processed": root / cfg["paths"]["processed_data_dir"],
        "quarantine": root / cfg["paths"]["quarantine_dir"],
        "uploads": root / cfg["paths"]["uploads_dir"],
        "sample": root / cfg["paths"]["sample_data_dir"],
        "interventions": root / cfg["paths"]["interventions_dir"],
    }


@st.cache_data(ttl=60)
def load_json_file(path_str: str) -> dict:
    """Load a JSON file safely."""
    path = Path(path_str)
    if not path.is_file():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(ttl=60)
def load_csv_file(path_str: str) -> pd.DataFrame:
    """Load a CSV file safely."""
    path = Path(path_str)
    if not path.is_file():
        return pd.DataFrame()
    return pd.read_csv(path)


def load_all_dashboard_data() -> dict:
    """Load all pre-computed Phase 2-9 outputs into a single structured dictionary."""
    p = get_paths()
    proc = p["processed"]
    return {
        "paths": p,
        "project_cfg": load_project_config(),
        "commodities_cfg": load_commodities_config(),
        "risk_cfg": load_risk_config(),
        "trips": load_csv_file(str(proc / "trips_scored_alerts.csv")),
        "route_profiles": load_csv_file(str(proc / "route_profiles.csv")),
        "rc_clustered": load_csv_file(str(proc / "route_commodity_clustered.csv")),
        "cluster_profiles": load_csv_file(str(proc / "cluster_profiles.csv")),
        "k_selection": load_csv_file(str(proc / "kmeans_k_selection.csv")),
        "fpg_rules": load_csv_file(str(proc / "fpgrowth_rules.csv")),
        "fpg_itemsets": load_csv_file(str(proc / "fpgrowth_itemsets.csv")),
        "recommendations": load_csv_file(str(proc / "recommendations.csv")),
        "priority_recs": load_csv_file(str(proc / "priority_recommendations.csv")),
        "monitoring_90d": load_csv_file(str(proc / "route_monitoring_90d.csv")),
        "weight_sensitivity": load_csv_file(str(proc / "weight_sensitivity.csv")),
        "fao_ranges": load_csv_file(str(proc / "fao_reference_ranges.csv")),
        "loss_by_month": load_csv_file(str(proc / "loss_by_month.csv")),
        "loss_by_season": load_csv_file(str(proc / "loss_by_season.csv")),
        "loss_by_commodity": load_csv_file(str(proc / "loss_by_commodity.csv")),
        "loss_by_route": load_csv_file(str(proc / "loss_by_route.csv")),
        "loss_by_cluster": load_csv_file(str(proc / "loss_by_cluster.csv")),
        "quarantined": load_csv_file(str(p["quarantine"] / "quarantined_trips.csv")),
        "tracker": load_csv_file(str(p["interventions"] / "intervention_tracker.csv")),
        "quality_summary": load_json_file(str(proc / "quality_summary.json")),
        "anomaly_summary": load_json_file(str(proc / "anomaly_summary.json")),
        "kmeans_summary": load_json_file(str(proc / "kmeans_summary.json")),
        "fpg_summary": load_json_file(str(proc / "fpgrowth_summary.json")),
        "als_status": load_json_file(str(proc / "als_status.json")),
        "risk_summary": load_json_file(str(proc / "risk_confidence_summary.json")),
        "alerts_summary": load_json_file(str(proc / "alerts_summary.json")),
        "trust_report": load_json_file(str(proc / "model_trust_report.json")),
    }


def render_provenance_badge(trips_df: pd.DataFrame, context: str = "") -> None:
    """Render a consistent Actual / Derived / Synthetic / Simulated provenance banner."""
    if trips_df.empty or "Record_Type" not in trips_df.columns:
        st.info("Data provenance: No trip rows loaded yet.")
        return
    counts = trips_df["Record_Type"].value_counts().to_dict()
    parts = [f"{k}: {v:,}" for k, v in counts.items()]
    extra = f" | {context}" if context else ""
    st.caption(f"Data Provenance — {' | '.join(parts)}{extra}")


def make_bar_chart(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    title: str,
    ylabel: str,
    color: str = "#2E7D32",
    rotate_x: int = 25,
) -> plt.Figure:
    """Create a clean agriculture-themed Matplotlib bar chart."""
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    ax.bar(df[x_col].astype(str), df[y_col].astype(float), color=color, edgecolor="#1B5E20", alpha=0.9)
    ax.set_title(title, fontsize=11, fontweight="bold", color="#1B3A24")
    ax.set_ylabel(ylabel, fontsize=9)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.tick_params(axis="x", rotation=rotate_x, labelsize=8.5)
    fig.tight_layout()
    return fig
