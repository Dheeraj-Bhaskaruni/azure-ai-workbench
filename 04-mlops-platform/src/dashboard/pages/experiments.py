"""
Streamlit experiments page.
"""
from __future__ import annotations

import streamlit as st
import requests
from typing import Any

API_BASE = "http://localhost:8000/api/v1"


def render() -> None:
    st.title("Experiment Tracking")

    tab1, tab2, tab3 = st.tabs(["Experiments", "Create Experiment", "Compare Runs"])

    with tab1:
        _render_experiment_list()

    with tab2:
        _render_create_experiment()

    with tab3:
        _render_compare_runs()


def _render_experiment_list() -> None:
    st.subheader("All Experiments")
    try:
        resp = requests.get(f"{API_BASE}/experiments", timeout=5)
        if resp.status_code == 200:
            experiments = resp.json()
            if not experiments:
                st.info("No experiments found. Create one to get started.")
                return

            for exp in experiments:
                with st.expander(f"📊 {exp['name']} ({exp['num_runs']} runs)"):
                    st.write(f"**ID:** {exp['id']}")
                    st.write(f"**Description:** {exp.get('description', 'N/A')}")
                    st.write(f"**Tags:** {exp.get('tags', {})}")
                    st.write(f"**Created:** {exp['created_at']}")
        else:
            st.warning(f"API returned status {resp.status_code}")
    except requests.ConnectionError:
        st.warning("Cannot connect to API. Start the backend with `make api`.")


def _render_create_experiment() -> None:
    st.subheader("Create New Experiment")

    with st.form("create_experiment"):
        name = st.text_input("Experiment Name")
        description = st.text_area("Description")
        tags_str = st.text_input("Tags (comma-separated key=value pairs)", placeholder="team=ml,project=fraud")

        submitted = st.form_submit_button("Create Experiment")
        if submitted and name:
            tags: dict[str, str] = {}
            if tags_str:
                for pair in tags_str.split(","):
                    if "=" in pair:
                        k, v = pair.strip().split("=", 1)
                        tags[k.strip()] = v.strip()

            try:
                resp = requests.post(
                    f"{API_BASE}/experiments",
                    json={"name": name, "description": description, "tags": tags},
                    timeout=5,
                )
                if resp.status_code == 201:
                    st.success(f"Experiment '{name}' created!")
                else:
                    st.error(f"Failed: {resp.text}")
            except requests.ConnectionError:
                st.error("Cannot connect to API.")


def _render_compare_runs() -> None:
    st.subheader("Compare Runs")
    st.info("Select runs from an experiment to compare metrics and parameters side-by-side.")

    experiment_id = st.text_input("Experiment ID")
    if experiment_id:
        st.info("Run comparison will be available once experiments have completed runs.")
