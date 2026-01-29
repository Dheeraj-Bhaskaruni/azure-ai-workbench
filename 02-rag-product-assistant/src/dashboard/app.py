"""Streamlit chat interface with source display for the RAG Product Assistant."""

from __future__ import annotations

import json
from typing import Any

import requests
import streamlit as st

API_BASE = "http://localhost:8080/api/v1"


def init_session_state() -> None:
    """Initialize Streamlit session state variables."""
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "api_base" not in st.session_state:
        st.session_state.api_base = API_BASE
    if "collection" not in st.session_state:
        st.session_state.collection = "products"
    if "top_k" not in st.session_state:
        st.session_state.top_k = 5
    if "use_mmr" not in st.session_state:
        st.session_state.use_mmr = False


def send_query(query: str) -> dict[str, Any]:
    """Send a query to the RAG API and return the response."""
    payload = {
        "query": query,
        "collection": st.session_state.collection,
        "top_k": st.session_state.top_k,
        "use_mmr": st.session_state.use_mmr,
        "stream": False,
    }
    try:
        resp = requests.post(
            f"{st.session_state.api_base}/query",
            json=payload,
            timeout=60,
        )
        resp.raise_for_status()
        return resp.json()
    except requests.RequestException as e:
        return {"answer": f"Error communicating with API: {str(e)}", "sources": [], "citations": []}


def render_sources(sources: list[dict[str, Any]]) -> None:
    """Render source documents in an expandable section."""
    if not sources:
        return

    with st.expander(f"Sources ({len(sources)})", expanded=False):
        for i, source in enumerate(sources, 1):
            score = source.get("score", 0.0)
            content = source.get("content", "")
            metadata = source.get("metadata", {})
            source_name = metadata.get("source", "Unknown")

            st.markdown(f"**[{i}] {source_name}** (score: {score:.3f})")
            st.text(content[:500] + "..." if len(content) > 500 else content)
            if i < len(sources):
                st.divider()


def main() -> None:
    """Main Streamlit application."""
    st.set_page_config(
        page_title="RAG Product Assistant",
        page_icon="🔍",
        layout="wide",
    )

    st.title("RAG Product Assistant")

    init_session_state()

    # Sidebar settings
    with st.sidebar:
        st.header("Settings")
        st.session_state.api_base = st.text_input("API Base URL", value=st.session_state.api_base)
        st.session_state.collection = st.text_input("Collection", value=st.session_state.collection)
        st.session_state.top_k = st.slider("Top K Results", min_value=1, max_value=20, value=st.session_state.top_k)
        st.session_state.use_mmr = st.checkbox("Use MMR Reranking", value=st.session_state.use_mmr)

        if st.button("Clear Chat"):
            st.session_state.messages = []
            st.rerun()

    # Display chat history
    for message in st.session_state.messages:
        role = message["role"]
        with st.chat_message(role):
            st.markdown(message["content"])
            if role == "assistant" and "sources" in message:
                render_sources(message["sources"])
            if "guardrail_flags" in message and message["guardrail_flags"]:
                st.warning(f"Guardrail flags: {', '.join(message['guardrail_flags'])}")

    # Chat input
    if user_input := st.chat_input("Ask a question about products..."):
        # Add user message
        st.session_state.messages.append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)

        # Get response
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                response = send_query(user_input)

            answer = response.get("answer", "No response received.")
            sources = response.get("sources", [])
            guardrail_flags = response.get("guardrail_flags", [])

            st.markdown(answer)
            render_sources(sources)

            if guardrail_flags:
                st.warning(f"Guardrail flags: {', '.join(guardrail_flags)}")

            st.session_state.messages.append({
                "role": "assistant",
                "content": answer,
                "sources": sources,
                "guardrail_flags": guardrail_flags,
            })


if __name__ == "__main__":
    main()
