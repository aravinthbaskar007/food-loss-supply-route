"""Main Streamlit application (14 pages) with dark-green grouped navigation and Run Pipeline button.

Reads saved pipeline outputs ONLY on page navigation and never triggers Spark automatically.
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
    trigger_pipeline_rerun,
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
    [data-testid="stAppViewContainer"] {
        background-color: #F7FAF5;
    }
    [data-testid="stHeader"] {
        background-color: #F7FAF5;
    }
    [data-testid="stSidebar"] {
        background-color: #1B4332;
        color: #FFFFFF;
    }
    [data-testid="stSidebar"] * {
        color: #F1F8E9;
    }
    [data-testid="stSidebar"] hr {
        border-color: #2D6A4F;
    }
    [data-testid="stSidebar"] button {
        background-color: #2D6A4F;
        color: #FFFFFF !important;
        border: 1px solid #74C69D;
        border-radius: 8px;
    }
    [data-testid="stSidebar"] button:hover {
        background-color: #40916C;
        border-color: #B7E4C7;
    }
    div[data-testid="stMetric"] {
        background-color: #FFFFFF;
        border: 1px solid #C8E6C9;
        border-left: 5px solid #2E7D32;
        border-radius: 10px;
        padding: 12px 14px;
        box-shadow: 0 1px 3px rgba(27, 67, 50, 0.08);
    }
    div[data-testid="stMetricValue"] {
        font-size: 1.45rem !important;
        white-space: normal !important;
        overflow-wrap: anywhere !important;
    }
    div[data-testid="stMetricLabel"] {
        font-size: 0.85rem !important;
        white-space: normal !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

NAV_GROUPS = {
    "📊 Core & Data": {
        "🏠 1. Overview": page_1_overview,
        "🧪 2. Data & Quality": page_2_data_explorer_quality,
        "🥬 3. Commodity": page_3_commodity,
        "🛣️ 4. Routes": page_4_route_profiles,
    },
    "🤖 Spark MLlib & Advice": {
        "⚙️ 5. Machine Learning": page_5_machine_learning,
        "💡 6. Recommendations": page_6_recommendations,
        "🎛️ 7. What-If": page_7_what_if,
    },
    "🌡️ Monitoring & Risk": {
        "🌦️ 8. Seasonal": page_8_seasonal,
        "🚨 9. Alerts": page_9_alerts_anomalies,
        "🌡️ 10. Temp & Shelf Life": page_10_temp_shelf_life,
    },
    "💰 Impact & Governance": {
        "💰 11. Economic & SDG 2": page_11_economic_sdg2,
        "📝 12. Interventions": page_12_interventions,
        "🧭 13. Route Intelligence": page_13_route_intelligence,
        "🛡️ 14. Model Trust": page_14_model_trust_confidence,
    },
}

PAGES = {
    page_name: fn
    for group_pages in NAV_GROUPS.values()
    for page_name, fn in group_pages.items()
}


def main() -> None:
    """Render grouped dark-green sidebar navigation and dispatch to the selected page."""
    st.sidebar.title("🌾 Agri-Route Profiler")
    st.sidebar.caption("Spark MLlib (K-Means + FP-Growth) | SDG 2: Zero Hunger")

    selected_group = st.sidebar.radio(
        "Section",
        list(NAV_GROUPS.keys()),
        key="nav_group",
    )
    group_pages = NAV_GROUPS[selected_group]
    selected_page = st.sidebar.radio(
        "Page",
        list(group_pages.keys()),
        key=f"nav_page_{selected_group}",
    )

    with st.sidebar:
        st.markdown("---")
        trigger_pipeline_rerun("sidebar_run_pipeline", label="🚀 Run pipeline")
        if st.button("🔄 Reload Saved Outputs", key="sidebar_reload"):
            st.cache_data.clear()
            st.rerun()

    st.sidebar.markdown("---")
    st.sidebar.caption("Dashboard reads saved Parquet/CSV/JSON outputs; Spark runs ONLY when you click 'Run pipeline'.")

    if "pipeline_run_msg" in st.session_state:
        st.success(st.session_state.pop("pipeline_run_msg"))

    data = load_all_dashboard_data()
    PAGES[selected_page](data)


if __name__ == "__main__":
    main()
