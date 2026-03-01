"""Streamlit dashboard for the LLM Fine-Tuning Pipeline.

Tabs: Dataset Analysis, Training Monitor, Evaluation Results, Model Card.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional


def main():
    """Main Streamlit application entry point."""
    import streamlit as st

    st.set_page_config(
        page_title="LLM Fine-Tuning Dashboard",
        page_icon="🔧",
        layout="wide",
    )

    st.title("LLM Fine-Tuning Pipeline Dashboard")

    # Sidebar
    with st.sidebar:
        st.header("Configuration")
        config_path = st.text_input("Config YAML Path", value="")
        output_dir = st.text_input("Output Directory", value="./outputs")
        st.divider()
        st.markdown("**Pipeline Status**")
        st.info("Ready")

    # Tabs
    tab_dataset, tab_training, tab_eval, tab_model_card = st.tabs([
        "Dataset Analysis",
        "Training Monitor",
        "Evaluation Results",
        "Model Card",
    ])

    with tab_dataset:
        _render_dataset_tab(st, output_dir)

    with tab_training:
        _render_training_tab(st, output_dir)

    with tab_eval:
        _render_eval_tab(st, output_dir)

    with tab_model_card:
        _render_model_card_tab(st, output_dir)


def _render_dataset_tab(st, output_dir: str):
    """Render the dataset analysis tab."""
    st.header("Dataset Analysis")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Dataset Statistics")
        stats_path = Path(output_dir) / "dataset_stats.json"
        if stats_path.exists():
            with open(stats_path) as f:
                stats = json.load(f)

            st.metric("Total Examples", stats.get("num_examples", "N/A"))
            st.metric("Avg Tokens", f"{stats.get('avg_tokens', 0):.1f}")
            st.metric("Vocab Size", stats.get("vocab_size", "N/A"))

            # Length distribution chart
            length_dist = stats.get("length_distribution", {})
            if length_dist:
                st.bar_chart(length_dist)
        else:
            st.info("No dataset statistics found. Run data analysis first.")

    with col2:
        st.subheader("Token Distribution")
        if stats_path.exists():
            with open(stats_path) as f:
                stats = json.load(f)

            st.metric("Min Tokens", stats.get("min_tokens", "N/A"))
            st.metric("Max Tokens", stats.get("max_tokens", "N/A"))
            st.metric("P95 Tokens", f"{stats.get('p95_tokens', 0):.0f}")
            st.metric("Duplicates", stats.get("duplicate_count", "N/A"))

    # Topic clusters
    st.subheader("Topic Clusters")
    if stats_path.exists():
        with open(stats_path) as f:
            stats = json.load(f)
        clusters = stats.get("topic_clusters", [])
        if clusters:
            for cluster in clusters[:5]:
                with st.expander(
                    f"Cluster {cluster['cluster_id']} ({cluster['percentage']}%)"
                ):
                    st.write(f"**Examples:** {cluster['count']}")
                    st.write(f"**Top Terms:** {', '.join(cluster['top_terms'][:10])}")
        else:
            st.info("No topic clusters available.")


def _render_training_tab(st, output_dir: str):
    """Render the training monitoring tab."""
    st.header("Training Monitor")

    # Training metrics
    metrics_path = Path(output_dir) / "training_metrics.json"
    if metrics_path.exists():
        with open(metrics_path) as f:
            metrics_history = json.load(f)

        if metrics_history:
            col1, col2, col3 = st.columns(3)

            latest = metrics_history[-1]
            with col1:
                st.metric("Current Step", latest.get("step", "N/A"))
            with col2:
                st.metric("Train Loss", f"{latest.get('train_loss', 0):.4f}")
            with col3:
                st.metric("Eval Loss", f"{latest.get('eval_loss', 0):.4f}")

            # Loss curves
            st.subheader("Loss Curves")
            import pandas as pd

            df = pd.DataFrame(metrics_history)
            if "step" in df.columns:
                loss_cols = [c for c in df.columns if "loss" in c.lower()]
                if loss_cols:
                    st.line_chart(df.set_index("step")[loss_cols])

            # Learning rate schedule
            if "learning_rate" in df.columns:
                st.subheader("Learning Rate")
                st.line_chart(df.set_index("step")["learning_rate"])
    else:
        st.info("No training metrics found. Start training to see live metrics.")

    # GPU memory
    st.subheader("GPU Memory Usage")
    gpu_metrics_path = Path(output_dir) / "gpu_metrics.json"
    if gpu_metrics_path.exists():
        with open(gpu_metrics_path) as f:
            gpu_data = json.load(f)
        if gpu_data:
            import pandas as pd
            gpu_df = pd.DataFrame(gpu_data)
            st.line_chart(gpu_df.set_index("step")[["allocated_mb", "peak_mb"]])
    else:
        st.info("No GPU metrics available.")


def _render_eval_tab(st, output_dir: str):
    """Render the evaluation results tab."""
    st.header("Evaluation Results")

    eval_path = Path(output_dir) / "eval_results.json"
    if eval_path.exists():
        with open(eval_path) as f:
            eval_results = json.load(f)

        # Metrics table
        st.subheader("Metrics Summary")
        metrics = eval_results.get("metrics", eval_results)
        cols = st.columns(min(4, len(metrics)))
        for i, (metric, value) in enumerate(metrics.items()):
            if isinstance(value, (int, float)):
                cols[i % len(cols)].metric(metric, f"{value:.4f}")

        # Benchmark results
        benchmark_path = Path(output_dir) / "benchmark_results.json"
        if benchmark_path.exists():
            with open(benchmark_path) as f:
                benchmarks = json.load(f)

            st.subheader("Benchmark Scores")
            for bench_name, bench_data in benchmarks.items():
                score = bench_data if isinstance(bench_data, (int, float)) else bench_data.get("overall_score", 0)
                st.metric(bench_name.upper(), f"{score:.4f}")

        # Safety results
        safety_path = Path(output_dir) / "safety_results.json"
        if safety_path.exists():
            with open(safety_path) as f:
                safety = json.load(f)

            st.subheader("Safety Evaluation")
            safety_cols = st.columns(4)
            for i, (metric, value) in enumerate(safety.items()):
                if isinstance(value, (int, float)):
                    safety_cols[i % 4].metric(metric, f"{value:.4f}")
    else:
        st.info("No evaluation results found. Run evaluation first.")


def _render_model_card_tab(st, output_dir: str):
    """Render the model card tab."""
    st.header("Model Card")

    card_path = Path(output_dir) / "MODEL_CARD.md"
    if card_path.exists():
        with open(card_path) as f:
            card_content = f.read()
        st.markdown(card_content)

        # Download button
        st.download_button(
            "Download Model Card",
            card_content,
            file_name="MODEL_CARD.md",
            mime="text/markdown",
        )
    else:
        st.info("No model card generated yet.")

        # Manual generation
        if st.button("Generate Model Card"):
            st.warning("Load a config and run training first to auto-generate.")


if __name__ == "__main__":
    main()
