"""
Streamlit monitoring page.
"""
from __future__ import annotations

import streamlit as st
import requests

API_BASE = "http://localhost:8000/api/v1"


def render() -> None:
    st.title("Model Monitoring")

    tab1, tab2, tab3 = st.tabs(["Metrics", "Alerts", "Drift Detection"])

    with tab1:
        _render_metrics()

    with tab2:
        _render_alerts()

    with tab3:
        _render_drift()


def _render_metrics() -> None:
    st.subheader("Production Metrics")

    model_name = st.text_input("Model Name", key="metrics_model")
    window = st.selectbox("Time Window", [300, 900, 3600, 86400], format_func=lambda x: {300: "5 min", 900: "15 min", 3600: "1 hour", 86400: "24 hours"}[x])

    if model_name:
        try:
            resp = requests.get(f"{API_BASE}/monitoring/metrics/{model_name}", params={"window_seconds": window}, timeout=5)
            if resp.status_code == 200:
                data = resp.json()
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("Requests", data["request_count"])
                with col2:
                    st.metric("Error Rate", f"{data['error_rate']:.2%}")
                with col3:
                    st.metric("P50 Latency", f"{data['latency_p50_ms']:.1f}ms")
                with col4:
                    st.metric("P99 Latency", f"{data['latency_p99_ms']:.1f}ms")

                st.markdown("---")
                st.metric("Throughput", f"{data['throughput_rps']:.1f} req/s")
            else:
                st.warning("No metrics available.")
        except requests.ConnectionError:
            st.warning("Cannot connect to API.")
    else:
        st.info("Enter a model name to view metrics.")


def _render_alerts() -> None:
    st.subheader("Active Alerts")
    try:
        resp = requests.get(f"{API_BASE}/monitoring/alerts", timeout=5)
        if resp.status_code == 200:
            alerts = resp.json()
            if not alerts:
                st.success("No active alerts.")
                return

            for alert in alerts:
                severity_icon = {"critical": "🔴", "warning": "🟡", "info": "🔵"}.get(alert["severity"], "⚪")
                with st.expander(f"{severity_icon} {alert['title']} (x{alert['count']})"):
                    st.write(f"**Severity:** {alert['severity']}")
                    st.write(f"**Status:** {alert['status']}")
                    st.write(f"**Model:** {alert['model_name']}")
                    st.write(f"**First seen:** {alert['first_seen']}")
                    st.write(f"**Last seen:** {alert['last_seen']}")

                    col1, col2 = st.columns(2)
                    with col1:
                        if st.button("Acknowledge", key=f"ack_{alert['id']}"):
                            requests.post(f"{API_BASE}/monitoring/alerts/{alert['id']}/acknowledge", timeout=5)
                            st.rerun()
                    with col2:
                        if st.button("Resolve", key=f"res_{alert['id']}"):
                            requests.post(f"{API_BASE}/monitoring/alerts/{alert['id']}/resolve", timeout=5)
                            st.rerun()

        # Summary
        summary_resp = requests.get(f"{API_BASE}/monitoring/alerts/summary", timeout=5)
        if summary_resp.status_code == 200:
            summary = summary_resp.json()
            st.markdown("---")
            st.markdown("**Alert Summary**")
            cols = st.columns(4)
            with cols[0]:
                st.metric("Total", summary.get("total", 0))
            with cols[1]:
                st.metric("Active", summary.get("active", 0))
            with cols[2]:
                st.metric("Critical", summary.get("critical", 0))
            with cols[3]:
                st.metric("Resolved", summary.get("resolved", 0))

    except requests.ConnectionError:
        st.warning("Cannot connect to API.")


def _render_drift() -> None:
    st.subheader("Drift Detection")
    st.info(
        "Drift detection runs automatically on production traffic. "
        "Configure thresholds in Settings. Results will appear here when available."
    )

    model_name = st.text_input("Model Name", key="drift_model")
    if model_name:
        st.markdown("**Drift Status**")
        st.write("No drift data available yet. Ensure the monitoring pipeline is running.")
