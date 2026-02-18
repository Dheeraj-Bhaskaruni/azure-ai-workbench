"""
Streamlit main dashboard application.
"""
from __future__ import annotations

import streamlit as st


def main() -> None:
    st.set_page_config(
        page_title="MLOps Platform",
        page_icon="🔬",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.sidebar.title("MLOps Platform")
    st.sidebar.markdown("---")

    page = st.sidebar.radio(
        "Navigation",
        options=[
            "Overview",
            "Experiments",
            "Model Registry",
            "Pipelines",
            "Monitoring",
        ],
    )

    if page == "Overview":
        _render_overview()
    elif page == "Experiments":
        from src.dashboard.pages.experiments import render
        render()
    elif page == "Model Registry":
        from src.dashboard.pages.registry import render
        render()
    elif page == "Pipelines":
        from src.dashboard.pages.pipelines import render
        render()
    elif page == "Monitoring":
        from src.dashboard.pages.monitoring import render
        render()


def _render_overview() -> None:
    st.title("MLOps Platform Dashboard")
    st.markdown("Welcome to the MLOps Platform. Use the sidebar to navigate.")

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Active Models", "—", help="Number of models in production")
    with col2:
        st.metric("Running Pipelines", "—", help="Currently executing pipelines")
    with col3:
        st.metric("Active Alerts", "—", help="Unresolved alerts")
    with col4:
        st.metric("Experiments", "—", help="Total experiments")

    st.markdown("---")
    st.subheader("Quick Actions")

    action_col1, action_col2, action_col3 = st.columns(3)
    with action_col1:
        st.markdown("**Experiment Tracking**")
        st.markdown("Create, compare, and manage ML experiments.")
    with action_col2:
        st.markdown("**Model Registry**")
        st.markdown("Register, version, and promote models.")
    with action_col3:
        st.markdown("**Monitoring**")
        st.markdown("Monitor drift, quality, and performance.")

    st.markdown("---")
    st.subheader("System Status")
    st.info("Connect the dashboard to the API backend at http://localhost:8000 to see live data.")


if __name__ == "__main__":
    main()
