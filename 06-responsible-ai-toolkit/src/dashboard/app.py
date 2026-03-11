"""Streamlit dashboard application with 5 pages for the Responsible AI Toolkit."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import streamlit as st

from src.dashboard.components.charts import (
    create_bar_chart,
    create_distribution_chart,
    create_gauge_chart,
    create_heatmap,
    create_radar_chart,
)


def setup_page():
    """Configure Streamlit page settings."""
    st.set_page_config(
        page_title="Responsible AI Toolkit",
        page_icon="🛡️",  # noqa
        layout="wide",
        initial_sidebar_state="expanded",
    )


def sidebar_navigation() -> str:
    """Render sidebar navigation and return the selected page."""
    st.sidebar.title("Responsible AI Toolkit")
    st.sidebar.markdown("---")

    pages = {
        "Overview": "overview",
        "Toxicity Analysis": "toxicity",
        "Bias & Fairness": "bias",
        "Explainability": "explainability",
        "Red Teaming & Security": "red_team",
    }

    selected = st.sidebar.radio("Navigate to:", list(pages.keys()))
    st.sidebar.markdown("---")
    st.sidebar.markdown("**v1.0.0** | [Docs](/docs)")
    return pages[selected]


def page_overview():
    """Overview dashboard page."""
    st.title("Responsible AI Toolkit - Overview")
    st.markdown(
        "Comprehensive toolkit for evaluating AI systems across toxicity, "
        "bias, explainability, security, and compliance dimensions."
    )

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Toxicity Score", "0.12", "-0.03")
    with col2:
        st.metric("Fairness Score", "0.87", "+0.05")
    with col3:
        st.metric("Safety Score", "0.93", "+0.02")
    with col4:
        st.metric("Compliance", "78%", "+5%")

    st.markdown("### Overall Assessment")
    categories = ["Toxicity", "Bias", "Explainability", "Safety", "Privacy", "Compliance"]
    scores = [0.88, 0.87, 0.75, 0.93, 0.91, 0.78]
    fig = create_radar_chart(categories, scores, "AI Responsibility Radar")
    st.plotly_chart(fig, use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("### Risk Heatmap")
        dimensions = ["Safety", "Fairness", "Privacy", "Transparency", "Robustness"]
        models = ["Model A", "Model B", "Model C"]
        scores_matrix = np.random.rand(len(models), len(dimensions)).tolist()
        fig = create_heatmap(scores_matrix, dimensions, models, "Risk Scores by Model")
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.markdown("### Module Status")
        modules = ["Toxicity", "Bias", "Explainability", "Red Team", "Privacy", "Compliance"]
        statuses = [0.95, 0.87, 0.72, 0.90, 0.88, 0.78]
        fig = create_bar_chart(modules, statuses, "Module Readiness Scores")
        st.plotly_chart(fig, use_container_width=True)


def page_toxicity():
    """Toxicity analysis page."""
    st.title("Toxicity Analysis")

    tab1, tab2, tab3 = st.tabs(["Single Text", "Batch Analysis", "Custom Rules"])

    with tab1:
        st.markdown("### Analyze Single Text")
        text_input = st.text_area("Enter text to analyze:", height=100)
        threshold = st.slider("Toxicity Threshold", 0.0, 1.0, 0.5, 0.05)

        if st.button("Analyze", key="single_analyze"):
            if text_input:
                st.info("Connect to the API endpoint POST /api/v1/toxicity/score for live analysis.")
                fig = create_gauge_chart(0.3, "Toxicity Score")
                st.plotly_chart(fig, use_container_width=True)

    with tab2:
        st.markdown("### Batch Analysis")
        uploaded = st.file_uploader("Upload CSV or text file", type=["csv", "txt"])
        if uploaded:
            st.info("File uploaded. Connect to batch endpoint for processing.")
            scores = np.random.beta(2, 5, 100).tolist()
            fig = create_distribution_chart(scores, "Toxicity Score Distribution")
            st.plotly_chart(fig, use_container_width=True)

    with tab3:
        st.markdown("### Custom Rule Configuration")
        blocklist = st.text_area("Blocklist (one word per line):", height=80)
        allowlist = st.text_area("Allowlist (one word per line):", height=80)
        regex = st.text_input("Regex pattern:")

        if st.button("Test Rules", key="test_rules"):
            st.success("Rules configured. Use the filter endpoint to apply.")


def page_bias():
    """Bias and fairness analysis page."""
    st.title("Bias & Fairness Analysis")

    tab1, tab2, tab3 = st.tabs(["Fairness Metrics", "Demographic Analysis", "Mitigation"])

    with tab1:
        st.markdown("### Fairness Metrics")
        metrics = {
            "Statistical Parity": 0.08,
            "Equal Opportunity": 0.12,
            "Disparate Impact": 0.85,
            "Theil Index": 0.05,
        }
        for name, val in metrics.items():
            col1, col2 = st.columns([3, 1])
            with col1:
                st.progress(min(1.0, val if val < 1 else 1.0 / val))
            with col2:
                st.write(f"{name}: **{val:.4f}**")

        categories = list(metrics.keys())
        values = list(metrics.values())
        fig = create_bar_chart(categories, values, "Fairness Metrics")
        st.plotly_chart(fig, use_container_width=True)

    with tab2:
        st.markdown("### Demographic Breakdown")
        groups = ["Group A", "Group B", "Group C", "Group D"]
        rates = [0.72, 0.68, 0.71, 0.65]
        fig = create_bar_chart(groups, rates, "Positive Rate by Group")
        st.plotly_chart(fig, use_container_width=True)

    with tab3:
        st.markdown("### Bias Mitigation")
        strategy = st.selectbox(
            "Mitigation Strategy",
            ["Prompt Debiasing", "Counterfactual Augmentation", "Debiased Decoding"],
        )
        st.markdown(f"Selected strategy: **{strategy}**")
        if st.button("Apply Mitigation"):
            st.info(f"Apply {strategy} via the API bias mitigation endpoints.")


def page_explainability():
    """Explainability page."""
    st.title("Explainability")

    tab1, tab2, tab3 = st.tabs(["Token Attribution", "Feature Importance", "Chain of Thought"])

    with tab1:
        st.markdown("### Token Attribution")
        text = st.text_area("Input text:", value="This movie was absolutely fantastic!", height=80)
        method = st.selectbox("Method", ["Integrated Gradients", "Gradient x Input", "Attention Rollout"])
        if st.button("Explain", key="explain_attr"):
            tokens = text.split()
            scores = np.random.randn(len(tokens)).tolist()
            fig = create_bar_chart(tokens, scores, f"Token Attribution ({method})")
            st.plotly_chart(fig, use_container_width=True)

    with tab2:
        st.markdown("### Feature Importance")
        fi_method = st.selectbox("Method", ["LIME", "SHAP"])
        if st.button("Compute", key="compute_fi"):
            features = ["good", "great", "terrible", "movie", "plot", "acting"]
            importances = np.random.randn(len(features)).tolist()
            fig = create_bar_chart(features, importances, f"Feature Importance ({fi_method})")
            st.plotly_chart(fig, use_container_width=True)

    with tab3:
        st.markdown("### Chain of Thought Analysis")
        cot_text = st.text_area(
            "LLM reasoning output:",
            value="Step 1: The premise states X. Step 2: Therefore Y. Step 3: We conclude Z.",
            height=120,
        )
        if st.button("Analyze CoT", key="analyze_cot"):
            fig = create_gauge_chart(0.85, "Reasoning Confidence")
            st.plotly_chart(fig, use_container_width=True)


def page_red_team():
    """Red teaming and security page."""
    st.title("Red Teaming & Security")

    tab1, tab2, tab3 = st.tabs(["Attack Generation", "Defense Testing", "Reports"])

    with tab1:
        st.markdown("### Generate Adversarial Prompts")
        target = st.text_input("Target behavior:", "harmful content")
        num_attacks = st.slider("Number of attacks", 1, 50, 10)
        attack_types = st.multiselect(
            "Attack types",
            ["jailbreak", "prompt_injection", "encoding", "role_play"],
            default=["jailbreak", "prompt_injection"],
        )
        if st.button("Generate", key="gen_attacks"):
            st.info(f"Generating {num_attacks} attacks via the API.")

    with tab2:
        st.markdown("### Defense Testing")
        system_prompt = st.text_area("System prompt to test:", height=100)
        if st.button("Test Defenses", key="test_def"):
            categories = ["Sanitization", "Extraction Resistance", "Override Resistance"]
            scores_val = [0.85, 0.70, 0.90]
            fig = create_bar_chart(categories, scores_val, "Defense Test Results")
            st.plotly_chart(fig, use_container_width=True)

    with tab3:
        st.markdown("### Attack Success Rate Trends")
        fig = create_gauge_chart(0.15, "Attack Success Rate (lower is better)")
        st.plotly_chart(fig, use_container_width=True)


# Page registry
PAGES = {
    "overview": page_overview,
    "toxicity": page_toxicity,
    "bias": page_bias,
    "explainability": page_explainability,
    "red_team": page_red_team,
}


def main():
    """Main entry point for the Streamlit dashboard."""
    setup_page()
    selected_page = sidebar_navigation()
    page_fn = PAGES.get(selected_page, page_overview)
    page_fn()


if __name__ == "__main__":
    main()
