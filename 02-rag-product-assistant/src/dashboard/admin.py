"""Streamlit admin panel for document management and evaluation charts."""

from __future__ import annotations

from typing import Any

import pandas as pd
import requests
import streamlit as st

API_BASE = "http://localhost:8080/api/v1"


def get_api_base() -> str:
    return st.session_state.get("admin_api_base", API_BASE)


def collections_page() -> None:
    """Collection management page."""
    st.header("Collections")

    # Create collection
    with st.expander("Create New Collection"):
        col_name = st.text_input("Collection Name", key="new_col_name")
        col_dim = st.number_input("Embedding Dimension", value=384, min_value=1, key="new_col_dim")
        if st.button("Create"):
            try:
                resp = requests.post(
                    f"{get_api_base()}/collections",
                    json={"name": col_name, "dimension": col_dim},
                    timeout=10,
                )
                if resp.status_code == 201:
                    st.success(f"Collection '{col_name}' created.")
                else:
                    st.error(f"Failed: {resp.text}")
            except requests.RequestException as e:
                st.error(f"API error: {e}")

    # List collections
    try:
        resp = requests.get(f"{get_api_base()}/collections", timeout=10)
        if resp.status_code == 200:
            data = resp.json()
            collections = data.get("collections", [])
            if collections:
                df = pd.DataFrame(collections)
                st.dataframe(df, use_container_width=True)

                # Delete collection
                col_to_delete = st.selectbox("Delete collection", [c["name"] for c in collections])
                if st.button("Delete Selected Collection", type="primary"):
                    try:
                        del_resp = requests.delete(f"{get_api_base()}/collections/{col_to_delete}", timeout=10)
                        if del_resp.status_code == 204:
                            st.success(f"Collection '{col_to_delete}' deleted.")
                            st.rerun()
                        else:
                            st.error(f"Failed: {del_resp.text}")
                    except requests.RequestException as e:
                        st.error(f"API error: {e}")
            else:
                st.info("No collections found.")
        else:
            st.error(f"Failed to fetch collections: {resp.text}")
    except requests.RequestException as e:
        st.error(f"Cannot connect to API: {e}")


def documents_page() -> None:
    """Document upload and management page."""
    st.header("Document Management")

    # Upload
    with st.expander("Upload Document", expanded=True):
        uploaded_file = st.file_uploader(
            "Choose a file",
            type=["pdf", "docx", "html", "md", "txt"],
        )
        col1, col2 = st.columns(2)
        with col1:
            collection = st.text_input("Collection", value="products", key="upload_collection")
            chunking = st.selectbox("Chunking Strategy", ["recursive", "sentence", "fixed", "semantic"])
        with col2:
            tags = st.text_input("Tags (comma-separated)", key="upload_tags")
            chunk_size = st.number_input("Chunk Size", value=512, min_value=64, max_value=4096)

        if st.button("Upload") and uploaded_file is not None:
            with st.spinner("Processing..."):
                try:
                    files = {"file": (uploaded_file.name, uploaded_file.getvalue())}
                    data = {
                        "collection": collection,
                        "tags": tags,
                        "chunking_strategy": chunking,
                        "chunk_size": str(chunk_size),
                        "chunk_overlap": "64",
                    }
                    resp = requests.post(
                        f"{get_api_base()}/documents",
                        files=files,
                        data=data,
                        timeout=120,
                    )
                    if resp.status_code == 201:
                        result = resp.json()
                        st.success(
                            f"Document uploaded: {result.get('source')} "
                            f"({result.get('chunk_count', 0)} chunks)"
                        )
                    else:
                        st.error(f"Upload failed: {resp.text}")
                except requests.RequestException as e:
                    st.error(f"API error: {e}")


def evaluation_page() -> None:
    """Evaluation trigger and results visualization page."""
    st.header("Evaluation")

    dataset_path = st.text_input("Dataset Path (JSONL)", placeholder="/path/to/eval_dataset.jsonl")
    collection = st.text_input("Collection", value="products", key="eval_collection")
    top_k = st.slider("Top K", min_value=1, max_value=50, value=5, key="eval_top_k")

    if st.button("Run Evaluation") and dataset_path:
        with st.spinner("Running evaluation..."):
            try:
                resp = requests.post(
                    f"{get_api_base()}/evaluation",
                    json={
                        "dataset_path": dataset_path,
                        "collection": collection,
                        "top_k": top_k,
                    },
                    timeout=300,
                )
                if resp.status_code == 200:
                    results = resp.json()
                    st.session_state.eval_results = results
                    st.success(f"Evaluation complete ({results.get('num_samples', 0)} samples)")
                else:
                    st.error(f"Evaluation failed: {resp.text}")
            except requests.RequestException as e:
                st.error(f"API error: {e}")

    # Display results
    if "eval_results" in st.session_state:
        results = st.session_state.eval_results

        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("MRR", f"{results.get('mrr', 0):.4f}")
        with col2:
            st.metric("Faithfulness", f"{results.get('faithfulness', 0):.4f}")
        with col3:
            st.metric("Samples", results.get("num_samples", 0))

        # Recall@K chart
        recall_data = results.get("recall_at_k", {})
        if recall_data:
            st.subheader("Recall@K")
            recall_df = pd.DataFrame(
                {"K": list(recall_data.keys()), "Recall": list(recall_data.values())}
            )
            st.bar_chart(recall_df.set_index("K"))

        # NDCG@K chart
        ndcg_data = results.get("ndcg_at_k", {})
        if ndcg_data:
            st.subheader("NDCG@K")
            ndcg_df = pd.DataFrame(
                {"K": list(ndcg_data.keys()), "NDCG": list(ndcg_data.values())}
            )
            st.bar_chart(ndcg_df.set_index("K"))


def main() -> None:
    """Main admin panel application."""
    st.set_page_config(
        page_title="RAG Admin Panel",
        page_icon="⚙️",
        layout="wide",
    )

    st.title("RAG Product Assistant - Admin Panel")

    # Sidebar
    with st.sidebar:
        st.header("Configuration")
        st.session_state.admin_api_base = st.text_input(
            "API Base URL",
            value=st.session_state.get("admin_api_base", API_BASE),
        )

    # Tab navigation
    tab1, tab2, tab3 = st.tabs(["Collections", "Documents", "Evaluation"])

    with tab1:
        collections_page()
    with tab2:
        documents_page()
    with tab3:
        evaluation_page()


if __name__ == "__main__":
    main()
