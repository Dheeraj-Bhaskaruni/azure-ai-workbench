"""End-to-end Azure ML Platform demo.

Exercises the FULL connected platform:
1. Azure Text Analytics (Data Pipeline) — NLP enrichment
2. Azure OpenAI (RAG Assistant) — question answering
3. Azure ML Model Registry (MLOps) — model management
4. Cross-service workflow orchestration
5. Platform health monitoring

Run with all services started (use start_platform.sh first).
Or run standalone — it directly calls Azure services for the parts that work without servers.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))


def banner(msg: str) -> None:
    print(f"\n{'='*65}")
    print(f"  {msg}")
    print(f"{'='*65}\n")


def try_request(url: str, method: str = "GET", json_data=None, timeout: float = 10.0):
    """Make HTTP request, return (success, data)."""
    try:
        with httpx.Client(timeout=timeout) as client:
            if method == "GET":
                r = client.get(url)
            else:
                r = client.post(url, json=json_data)
            r.raise_for_status()
            return True, r.json()
    except Exception as e:
        return False, str(e)


def main():
    GATEWAY = os.getenv("GATEWAY_URL", "http://localhost:9000")
    DATA_PIPELINE = os.getenv("DATA_PIPELINE_URL", "http://localhost:8001")
    RAG = os.getenv("RAG_ASSISTANT_URL", "http://localhost:8080")
    MLOPS = os.getenv("MLOPS_PLATFORM_URL", "http://localhost:8002")

    banner("Azure ML Platform — End-to-End Demo")
    print("This demo exercises the full connected platform.\n")

    results = {}

    # ── Step 1: Check Gateway Health ─────────────────────────────
    banner("Step 1: Platform Health Check")
    ok, data = try_request(f"{GATEWAY}/status")
    if ok:
        print(f"  Total services: {data['total_services']}")
        print(f"  Healthy: {data['healthy']}")
        for name, svc in data.get("services", {}).items():
            status = svc["status"]
            icon = "OK" if status == "healthy" else "DOWN"
            print(f"    [{icon}] {name} — {svc['url']} ({svc['response_time_ms']}ms)")
        results["gateway"] = True
    else:
        print(f"  Gateway not reachable. Running standalone mode.\n  ({data})")
        results["gateway"] = False

    # ── Step 2: Azure Text Analytics (Data Pipeline) ─────────────
    banner("Step 2: NLP Enrichment via Azure Text Analytics")
    test_docs = [
        "Azure Machine Learning provides automated ML, model management, and deployment capabilities for data scientists and ML engineers.",
        "The customer complained about high latency in our recommendation API. P99 latency exceeded 2 seconds during peak hours.",
        "Our team at Auburn University developed a novel approach to transfer learning that reduced training time by 40%.",
    ]

    ok, data = try_request(
        f"{DATA_PIPELINE}/api/v1/azure-nlp/analyze",
        method="POST",
        json_data={"documents": test_docs},
    )
    if ok:
        for i, doc in enumerate(data):
            sentiment = doc.get("sentiment", {}).get("sentiment", "N/A") if doc.get("sentiment") else "N/A"
            entities = doc.get("entities", {}).get("entities", []) if doc.get("entities") else []
            kps = doc.get("key_phrases", {}).get("key_phrases", []) if doc.get("key_phrases") else []
            print(f"  Doc {i}: sentiment={sentiment}")
            print(f"    Entities: {', '.join(e['text'] for e in entities[:4])}")
            print(f"    Key phrases: {', '.join(kps[:4])}")
        results["text_analytics"] = True
    else:
        # Try direct Azure call
        print(f"  Data Pipeline not reachable. Trying direct Azure call...")
        try:
            from dotenv import load_dotenv
            load_dotenv(str(ROOT / "01-llm-data-pipeline" / ".env"))
            sys.path.insert(0, str(ROOT / "01-llm-data-pipeline"))
            from src.azure_integration.text_analytics import AzureTextAnalytics

            endpoint = os.getenv("AZURE_TEXT_ANALYTICS_ENDPOINT")
            key = os.getenv("AZURE_TEXT_ANALYTICS_KEY")
            if endpoint and key:
                client = AzureTextAnalytics(endpoint=endpoint, api_key=key)
                sentiments = client.analyze_sentiment(test_docs)
                for s in sentiments:
                    if "error" not in s:
                        print(f"  Doc {s['id']}: {s['sentiment']} (pos={s['confidence']['positive']:.2f})")
                results["text_analytics"] = True
            else:
                print("  Azure Text Analytics not configured.")
                results["text_analytics"] = False
        except Exception as e:
            print(f"  Direct call failed: {e}")
            results["text_analytics"] = False

    # ── Step 3: RAG Query (Azure OpenAI) ─────────────────────────
    banner("Step 3: RAG Query via Azure OpenAI")
    ok, data = try_request(f"{RAG}/health")
    if ok:
        print(f"  RAG service health: {data}")
        # Try a query
        ok2, answer = try_request(
            f"{RAG}/api/v1/query",
            method="POST",
            json_data={"query": "What is machine learning?", "top_k": 3},
            timeout=30.0,
        )
        if ok2:
            print(f"  Answer: {str(answer.get('answer', ''))[:200]}...")
            results["rag"] = True
        else:
            print(f"  RAG query: {answer}")
            results["rag"] = False
    else:
        print(f"  RAG service not reachable. ({data})")
        results["rag"] = False

    # ── Step 4: MLOps — Azure ML Model Registry ─────────────────
    banner("Step 4: Azure ML Model Registry")
    ok, data = try_request(f"{MLOPS}/api/v1/azure-ml/workspace/verify")
    if ok:
        print(f"  Workspace connected: {data.get('connected', False)}")
        print(f"  Workspace: {data.get('workspace', 'N/A')}")

        ok2, models = try_request(f"{MLOPS}/api/v1/azure-ml/models")
        if ok2:
            print(f"  Models in registry: {len(models)}")
            for m in models[:5]:
                print(f"    - {m['name']} v{m['version']}  tags={list(m.get('tags', {}).keys())[:3]}")
            results["mlops"] = True
        else:
            results["mlops"] = False
    else:
        # Try direct Azure ML call
        print(f"  MLOps service not reachable. Trying direct Azure ML call...")
        try:
            sys.path.insert(0, str(ROOT / "04-mlops-platform"))
            from dotenv import load_dotenv
            load_dotenv(str(ROOT / "04-mlops-platform" / ".env"))
            from src.azure_ml.workspace import AzureMLWorkspaceManager
            from src.azure_ml.model_registry import AzureMLModelRegistry

            mgr = AzureMLWorkspaceManager(
                subscription_id=os.getenv("AZURE_ML_SUBSCRIPTION_ID", ""),
                resource_group=os.getenv("AZURE_ML_RESOURCE_GROUP", ""),
                workspace_name=os.getenv("AZURE_ML_WORKSPACE_NAME", ""),
            )
            if mgr.verify_connection():
                print(f"  Workspace: {os.getenv('AZURE_ML_WORKSPACE_NAME')} (connected)")
                reg = AzureMLModelRegistry(mgr.client)
                models = reg.list_models()
                print(f"  Models in registry: {len(models)}")
                for m in models[:5]:
                    print(f"    - {m['name']} v{m['version']}")
                results["mlops"] = True
            else:
                results["mlops"] = False
        except Exception as e:
            print(f"  Direct Azure ML call failed: {e}")
            results["mlops"] = False

    # ── Step 5: Cross-Service Workflow ────────────────────────────
    banner("Step 5: Cross-Service Workflow")
    if results.get("gateway"):
        ok, data = try_request(
            f"{GATEWAY}/workflows/run",
            method="POST",
            json_data={"workflow": "full_pipeline"},
            timeout=60.0,
        )
        if ok:
            print(f"  Workflow: {data['name']} [{data['status']}]")
            print(f"  Duration: {data.get('total_duration_ms', 0):.0f}ms")
            for step in data.get("steps", []):
                icon = "OK" if step["status"] == "completed" else "FAIL"
                print(f"    [{icon}] {step['name']} ({step['service']}) — {step['duration_ms']:.0f}ms")
            results["workflow"] = True
        else:
            print(f"  Workflow failed: {data}")
            results["workflow"] = False
    else:
        print("  Skipped (gateway not running)")
        results["workflow"] = False

    # ── Summary ──────────────────────────────────────────────────
    banner("Platform Demo Summary")
    total = len(results)
    passed = sum(1 for v in results.values() if v)
    print(f"  Results: {passed}/{total} components working\n")
    for component, ok in results.items():
        icon = "OK" if ok else "FAIL"
        print(f"    [{icon}] {component}")

    print(f"\n  Platform Architecture:")
    print(f"    Data Pipeline (NLP) → RAG Assistant (Q&A) → MLOps (Registry) → Serving")
    print(f"    All connected via Event Bus + API Gateway + Shared Azure ML Registry")
    print(f"\n  Azure Resources:")
    print(f"    • mlops-workspace (Azure ML)")
    print(f"    • rag-openai-svc (Azure OpenAI GPT-4o)")
    print(f"    • text-analytics-svc (Azure AI Language)")
    print(f"    • ai-batch-rg (southcentralus)")


if __name__ == "__main__":
    main()
