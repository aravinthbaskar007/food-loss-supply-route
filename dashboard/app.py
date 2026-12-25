"""Main Streamlit application (14 pages) for Food-Loss Supply Route Pattern Mining & Profiling.

Reads saved pipeline outputs only and does NOT rerun Spark on each page load.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

from dashboard.data_loader import load_all_dashboard_data
from dashboard.pages_core import (
    page_1_overview,
    page_2_data_explorer_quality,
    page_3_commodity,
    page_4_route_profiles,
    page_5_machine_learning,
    page_6_recommendations,
    page_7_what_if,
)
from dashboard.pages_insights import (
    page_8_seasonal,
    page_9_alerts_anomalies,
    page_10_temp_shelf_life,
    page_11_economic_sdg2,
    page_12_interventions,
    page_13_route_intelligence,
    page_14_model_trust_confidence,
)

st.set_page_config(
    page_title="Agri-Logistics Food-Loss Profiler (Spark MLlib)",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .main { background-color: #F7FAF5; }
    div[data-testid="stMetric"] {
        background-color: #FFFFFF;
        border: 1px solid #C8E6C9;
        border-radius: 8px;
        padding: 10px 14px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

PAGES = {
    "1. Overview": page_1_overview,
    "2. Data Explorer & Quality": page_2_data_explorer_quality,
    "3. Commodity": page_3_commodity,
    "4. Route Profiles": page_4_route_profiles,
    "5. Machine Learning": page_5_machine_learning,
    "6. Recommendations": page_6_recommendations,
    "7. What-If & Comparison": page_7_what_if,
    "8. Seasonal": page_8_seasonal,
    "9. Alerts & Anomalies": page_9_alerts_anomalies,
    "10. Temperature & Shelf Life": page_10_temp_shelf_life,
    "11. Economic & SDG 2 Impact": page_11_economic_sdg2,
    "12. Interventions": page_12_interventions,
    "13. Route Intelligence": page_13_route_intelligence,
    "14. Model Trust & Confidence": page_14_model_trust_confidence,
}


def main() -> None:
    """Render sidebar navigation and dispatch to the selected dashboard page."""
    st.sidebar.title("🌾 Agri-Route Food-Loss Profiler")
    st.sidebar.caption("Spark MLlib (K-Means + FP-Growth) | SDG 2: Zero Hunger")

    selected_page = st.sidebar.radio("Navigate Pages", list(PAGES.keys()))
    if st.sidebar.button("Reload Saved Pipeline Data"):
        st.cache_data.clear()
        st.rerun()

    st.sidebar.markdown("---")
    st.sidebar.caption("All metrics are read from saved pipeline outputs (no Spark rerun per page load).")

    data = load_all_dashboard_data()
    PAGES[selected_page](data)


if __name__ == "__main__":
    main()
