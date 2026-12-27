"""Cached data loaders, provenance badges, and Matplotlib chart helpers for the Streamlit dashboard.

Reads ONLY saved pipeline outputs (CSV/JSON) on page load and never triggers Spark automatically.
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


@st.cache_data(ttl=120)
def load_json_file(path_str: str) -> dict:
    """Load a JSON file safely."""
    path = Path(path_str)
    if not path.is_file():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(ttl=120)
def load_csv_file(path_str: str) -> pd.DataFrame:
    """Load a CSV file safely."""
    path = Path(path_str)
    if not path.is_file():
        return pd.DataFrame()
    return pd.read_csv(path)


def load_all_dashboard_data() -> dict:
    """Load all pre-computed Phase 2-9 outputs into a single cached dictionary."""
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
        "feature_summary": load_json_file(str(proc / "feature_summary.json")),
        "kmeans_summary": load_json_file(str(proc / "kmeans_summary.json")),
        "fpg_summary": load_json_file(str(proc / "fpgrowth_summary.json")),
        "als_status": load_json_file(str(proc / "als_status.json")),
        "risk_summary": load_json_file(str(proc / "risk_confidence_summary.json")),
        "alerts_summary": load_json_file(str(proc / "alerts_summary.json")),
        "recs_summary": load_json_file(str(proc / "recommendations_summary.json")),
        "phase9_summary": load_json_file(str(proc / "phase9_summary.json")),
        "trust_report": load_json_file(str(proc / "model_trust_report.json")),
        "pipeline_summary": load_json_file(str(proc / "pipeline_run_summary.json")),
    }


def render_page_header(title: str, explanation: str, trips_df: pd.DataFrame, context: str = "") -> None:
    """Render consistent page title, short plain-English explanation, and provenance badge."""
    st.header(title)
    st.markdown(f"<p style='color:#2D4A36; font-size:0.98rem; margin-top:-6px;'>{explanation}</p>", unsafe_allow_html=True)
    render_provenance_badge(trips_df, context)


def render_provenance_badge(trips_df: pd.DataFrame, context: str = "") -> None:
    """Render a consistent Actual / Derived / Synthetic / Simulated provenance banner."""
    if trips_df.empty or "Record_Type" not in trips_df.columns:
        st.caption("Data Provenance — No data loaded yet.")
        return
    counts = trips_df["Record_Type"].value_counts().to_dict()
    parts = [f"{k}: {v:,}" for k, v in counts.items()]
    extra = f" | {context}" if context else ""
    st.caption(f"Data Provenance — {' | '.join(parts)}{extra}")


def show_no_data(message: str = "No data matches the current selection.") -> None:
    """Consistent empty-state message when filtered results or files are empty."""
    st.info(f"No data — {message}")


def make_bar_chart(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    title: str,
    ylabel: str,
    color: str = "#2E7D32",
    rotate_x: int = 20,
) -> plt.Figure:
    """Create a clean agriculture-themed Matplotlib bar chart."""
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    ax.bar(df[x_col].astype(str), df[y_col].astype(float), color=color, edgecolor="#1B4332", alpha=0.92)
    ax.set_title(title, fontsize=11, fontweight="bold", color="#1B4332")
    ax.set_ylabel(ylabel, fontsize=9, color="#1B3A24")
    ax.set_facecolor("#FFFFFF")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.tick_params(axis="x", rotation=rotate_x, labelsize=8.5)
    fig.tight_layout()
    return fig


def make_line_chart(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    title: str,
    ylabel: str,
    color: str = "#2E7D32",
    rotate_x: int = 40,
) -> plt.Figure:
    """Create a clean agriculture-themed Matplotlib line chart."""
    fig, ax = plt.subplots(figsize=(8.0, 3.6))
    ax.plot(df[x_col].astype(str), df[y_col].astype(float), marker="o", color=color, linewidth=2.2)
    ax.set_title(title, fontsize=11, fontweight="bold", color="#1B4332")
    ax.set_ylabel(ylabel, fontsize=9, color="#1B3A24")
    ax.set_facecolor("#FFFFFF")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.tick_params(axis="x", rotation=rotate_x, labelsize=8)
    fig.tight_layout()
    return fig
