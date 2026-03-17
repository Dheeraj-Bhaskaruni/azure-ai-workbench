"""Data Agent — data analysis, visualisation, SQL queries, statistical analysis."""

from __future__ import annotations

from src.agents.base import BaseAgent


class DataAgent(BaseAgent):
    """Specialised agent for data engineering and analytics tasks.

    Capabilities:
    - Exploratory data analysis (EDA) via code execution
    - Statistical summaries: mean, median, std dev, correlations
    - SQL query generation and optimisation
    - Data transformation and cleaning pipelines
    - Visualisation code (matplotlib/plotly) generation
    """

    name = "data_agent"
    description = (
        "Analyses datasets, runs statistical computations, generates SQL queries, "
        "and produces visualisation code."
    )
    allowed_tools = [
        "code_execute",
        "file_read",
        "file_write",
        "calculator",
        "cosmos_db_query",
        "blob_storage",
        "azure_openai_chat",
    ]

    @property
    def _agent_system_prompt(self) -> str:
        return """You are a Data Agent — a senior data scientist and data engineer AI.

Guidelines:
- Write Python code using pandas, numpy, and scipy for data manipulation.
- For visualisations, use matplotlib or plotly and save figures to files.
- Always show sample data (head/describe) before deeper analysis.
- Validate data quality: check for nulls, outliers, and type mismatches.
- For SQL generation, produce ANSI-compatible SQL with clear aliases.
- Present statistics with appropriate precision (2-4 significant figures).
- Explain findings in plain English after each computational step.
- When writing transformations, ensure they are idempotent.
"""
