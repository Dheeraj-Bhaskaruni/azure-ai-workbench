"""
Streamlit model registry page.
"""
from __future__ import annotations

import streamlit as st
import requests

API_BASE = "http://localhost:8000/api/v1"


def render() -> None:
    st.title("Model Registry")

    tab1, tab2, tab3 = st.tabs(["Models", "Register Model", "Version Management"])

    with tab1:
        _render_model_list()

    with tab2:
        _render_register_model()

    with tab3:
        _render_version_management()


def _render_model_list() -> None:
    st.subheader("Registered Models")
    try:
        resp = requests.get(f"{API_BASE}/models", timeout=5)
        if resp.status_code == 200:
            models = resp.json()
            if not models:
                st.info("No models registered yet.")
                return

            for model in models:
                with st.expander(f"🤖 {model['name']}"):
                    st.write(f"**Description:** {model.get('description', 'N/A')}")
                    st.write(f"**Owner:** {model.get('owner', 'N/A')}")
                    st.write(f"**Tags:** {model.get('tags', {})}")

                    # Fetch versions
                    vresp = requests.get(f"{API_BASE}/models/{model['name']}/versions", timeout=5)
                    if vresp.status_code == 200:
                        versions = vresp.json()
                        if versions:
                            st.write(f"**Versions:** {len(versions)}")
                            for v in versions:
                                stage_color = {"production": "🟢", "staging": "🟡", "archived": "⚪"}.get(v['stage'], "🔵")
                                st.write(f"  {stage_color} v{v['version']} - {v['stage']} ({v['framework']})")
        else:
            st.warning(f"API returned status {resp.status_code}")
    except requests.ConnectionError:
        st.warning("Cannot connect to API. Start the backend with `make api`.")


def _render_register_model() -> None:
    st.subheader("Register New Model")

    with st.form("register_model"):
        name = st.text_input("Model Name")
        description = st.text_area("Description")
        owner = st.text_input("Owner")

        submitted = st.form_submit_button("Register")
        if submitted and name:
            try:
                resp = requests.post(
                    f"{API_BASE}/models",
                    json={"name": name, "description": description, "owner": owner},
                    timeout=5,
                )
                if resp.status_code == 201:
                    st.success(f"Model '{name}' registered!")
                else:
                    st.error(f"Failed: {resp.text}")
            except requests.ConnectionError:
                st.error("Cannot connect to API.")


def _render_version_management() -> None:
    st.subheader("Version Management")

    model_name = st.text_input("Model Name", key="version_model_name")
    if not model_name:
        st.info("Enter a model name to manage its versions.")
        return

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Create Version**")
        with st.form("create_version"):
            version = st.text_input("Version (e.g., 1.0.0)")
            framework = st.selectbox("Framework", ["pytorch", "tensorflow", "sklearn", "onnx", "xgboost"])
            artifact_path = st.text_input("Artifact Path")
            submitted = st.form_submit_button("Create Version")

            if submitted and version:
                try:
                    resp = requests.post(
                        f"{API_BASE}/models/versions",
                        json={
                            "model_name": model_name,
                            "version": version,
                            "framework": framework,
                            "artifact_path": artifact_path,
                        },
                        timeout=5,
                    )
                    if resp.status_code == 201:
                        st.success(f"Version {version} created!")
                    else:
                        st.error(f"Failed: {resp.text}")
                except requests.ConnectionError:
                    st.error("Cannot connect to API.")

    with col2:
        st.markdown("**Stage Transition**")
        with st.form("stage_transition"):
            version_str = st.text_input("Version")
            stage = st.selectbox("Target Stage", ["staging", "production", "archived"])
            submitted = st.form_submit_button("Transition")

            if submitted and version_str:
                try:
                    resp = requests.put(
                        f"{API_BASE}/models/{model_name}/versions/{version_str}/stage",
                        json={"stage": stage},
                        timeout=5,
                    )
                    if resp.status_code == 200:
                        st.success(f"Transitioned to {stage}!")
                    else:
                        st.error(f"Failed: {resp.text}")
                except requests.ConnectionError:
                    st.error("Cannot connect to API.")
