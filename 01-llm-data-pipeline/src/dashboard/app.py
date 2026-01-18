"""Streamlit dashboard for LLM Data Pipeline monitoring."""

import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd


def main():
    st.set_page_config(page_title="LLM Data Pipeline", layout="wide")
    st.title("LLM Data Pipeline Dashboard")

    page = st.sidebar.radio("Navigation", [
        "Dataset Overview", "Annotation Progress", "Evaluation Results", "Data Lineage",
    ])

    if page == "Dataset Overview":
        render_dataset_overview()
    elif page == "Annotation Progress":
        render_annotation_progress()
    elif page == "Evaluation Results":
        render_evaluation_results()
    elif page == "Data Lineage":
        render_data_lineage()


def render_dataset_overview():
    st.header("Dataset Overview")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Datasets", "12")
    col2.metric("Total Records", "1.2M")
    col3.metric("Avg Quality Score", "0.78")
    col4.metric("PII-Free", "99.2%")

    st.subheader("Quality Score Distribution")
    scores = pd.DataFrame({
        "quality_score": [0.3, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95],
        "count": [50, 120, 200, 350, 500, 700, 900, 800, 600, 400, 200, 80],
    })
    fig = px.bar(scores, x="quality_score", y="count", title="Quality Score Distribution")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Processing Pipeline Stats")
    pipeline_data = pd.DataFrame({
        "Step": ["Ingested", "Cleaned", "Deduplicated", "PII Redacted", "Quality Filtered"],
        "Count": [100000, 95000, 82000, 82000, 75000],
    })
    fig = px.funnel(pipeline_data, x="Count", y="Step", title="Processing Funnel")
    st.plotly_chart(fig, use_container_width=True)


def render_annotation_progress():
    st.header("Annotation Progress")
    col1, col2, col3 = st.columns(3)
    col1.metric("Total Tasks", "5,000")
    col2.metric("Completed", "3,200")
    col3.metric("Agreement Score", "0.82")

    progress = 3200 / 5000
    st.progress(progress, text=f"{progress:.0%} Complete")

    st.subheader("Annotator Performance")
    annotator_data = pd.DataFrame({
        "Annotator": ["Alice", "Bob", "Charlie", "Diana"],
        "Tasks Completed": [900, 850, 800, 650],
        "Agreement Score": [0.88, 0.82, 0.85, 0.79],
    })
    st.dataframe(annotator_data, use_container_width=True)


def render_evaluation_results():
    st.header("Evaluation Results")

    st.subheader("Model Leaderboard")
    leaderboard = pd.DataFrame({
        "Model": ["GPT-4", "Llama-2-70B", "Mistral-7B", "Phi-2"],
        "BLEU": [0.42, 0.38, 0.35, 0.30],
        "ROUGE-L": [0.55, 0.50, 0.47, 0.42],
        "BERTScore": [0.89, 0.85, 0.82, 0.78],
        "Exact Match": [0.65, 0.58, 0.52, 0.45],
    })
    st.dataframe(leaderboard, use_container_width=True)

    st.subheader("Metric Comparison")
    fig = go.Figure()
    for _, row in leaderboard.iterrows():
        fig.add_trace(go.Bar(
            name=row["Model"],
            x=["BLEU", "ROUGE-L", "BERTScore", "Exact Match"],
            y=[row["BLEU"], row["ROUGE-L"], row["BERTScore"], row["Exact Match"]],
        ))
    fig.update_layout(barmode="group", yaxis_range=[0, 1])
    st.plotly_chart(fig, use_container_width=True)


def render_data_lineage():
    st.header("Data Lineage")
    st.info("Data lineage visualization shows the flow of data through the pipeline.")

    lineage_data = {
        "steps": [
            {"name": "Web Scraping", "records": 50000, "status": "complete"},
            {"name": "API Collection", "records": 30000, "status": "complete"},
            {"name": "Text Cleaning", "records": 72000, "status": "complete"},
            {"name": "Deduplication", "records": 65000, "status": "complete"},
            {"name": "PII Redaction", "records": 65000, "status": "complete"},
            {"name": "Quality Filter", "records": 58000, "status": "complete"},
        ]
    }
    for step in lineage_data["steps"]:
        st.write(f"**{step['name']}**: {step['records']:,} records - {step['status']}")


if __name__ == "__main__":
    main()
