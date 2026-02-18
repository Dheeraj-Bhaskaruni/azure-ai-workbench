"""
Streamlit CI/CD pipelines page.
"""
from __future__ import annotations

import streamlit as st
import requests

API_BASE = "http://localhost:8000/api/v1"


def render() -> None:
    st.title("CI/CD Pipelines")

    tab1, tab2 = st.tabs(["Pipeline List", "Create Pipeline"])

    with tab1:
        _render_pipeline_list()

    with tab2:
        _render_create_pipeline()


def _render_pipeline_list() -> None:
    st.subheader("All Pipelines")
    try:
        resp = requests.get(f"{API_BASE}/pipelines", timeout=5)
        if resp.status_code == 200:
            pipelines = resp.json()
            if not pipelines:
                st.info("No pipelines created yet.")
                return

            for p in pipelines:
                state_icon = {
                    "created": "⚪",
                    "validating": "🔄",
                    "testing": "🔄",
                    "evaluating": "🔄",
                    "awaiting_approval": "⏳",
                    "deploying": "🚀",
                    "monitoring": "👁",
                    "completed": "✅",
                    "failed": "❌",
                    "rolled_back": "⏪",
                }.get(p["state"], "❓")

                with st.expander(f"{state_icon} {p['model_name']} v{p['model_version']} - {p['state']}"):
                    st.write(f"**Pipeline ID:** {p['id']}")
                    st.write(f"**State:** {p['state']}")
                    st.write(f"**Created:** {p['created_at']}")

                    if p.get("error"):
                        st.error(f"Error: {p['error']}")

                    if p.get("steps"):
                        st.markdown("**Steps:**")
                        for step in p["steps"]:
                            icon = "✅" if step["status"] == "success" else "❌" if step["status"] == "failed" else "⏭"
                            st.write(f"  {icon} {step['step_name']} - {step['status']} ({step.get('duration_seconds', 0):.1f}s)")

                    col1, col2 = st.columns(2)
                    with col1:
                        if p["state"] == "created":
                            if st.button("Run", key=f"run_{p['id']}"):
                                requests.post(f"{API_BASE}/pipelines/{p['id']}/run", timeout=30)
                                st.rerun()
                    with col2:
                        if p["state"] == "failed":
                            if st.button("Retry", key=f"retry_{p['id']}"):
                                requests.post(f"{API_BASE}/pipelines/{p['id']}/retry", timeout=30)
                                st.rerun()
        else:
            st.warning(f"API returned status {resp.status_code}")
    except requests.ConnectionError:
        st.warning("Cannot connect to API. Start the backend with `make api`.")


def _render_create_pipeline() -> None:
    st.subheader("Create New Pipeline")

    with st.form("create_pipeline"):
        model_name = st.text_input("Model Name")
        model_version = st.text_input("Model Version")
        target_stage = st.selectbox("Target Stage", ["staging", "production"])
        strategy = st.selectbox("Deployment Strategy", ["blue_green", "canary", "shadow"])
        auto_approve = st.checkbox("Auto-approve")

        submitted = st.form_submit_button("Create Pipeline")
        if submitted and model_name and model_version:
            try:
                resp = requests.post(
                    f"{API_BASE}/pipelines",
                    json={
                        "model_name": model_name,
                        "model_version": model_version,
                        "target_stage": target_stage,
                        "deployment_strategy": strategy,
                        "auto_approve": auto_approve,
                    },
                    timeout=5,
                )
                if resp.status_code == 201:
                    data = resp.json()
                    st.success(f"Pipeline created: {data['id']}")
                else:
                    st.error(f"Failed: {resp.text}")
            except requests.ConnectionError:
                st.error("Cannot connect to API.")
