# Azure AI Workbench

A collection of production-grade machine learning and AI projects built on Azure, demonstrating end-to-end ML engineering practices from data pipelines to model deployment.

## Projects

| # | Project | Description | Key Technologies |
|---|---------|-------------|-----------------|
| 01 | **LLM Data Pipeline** | Scalable data ingestion, cleaning, and NLP processing pipeline | FastAPI, spaCy, Azure Blob Storage |
| 02 | **RAG Product Assistant** | Retrieval-Augmented Generation system with vector search | ChromaDB, Sentence Transformers, Azure OpenAI |
| 03 | **Model Optimization & Serving** | Quantization (GPTQ/AWQ) and optimized model inference | PyTorch, ONNX Runtime, TorchServe |
| 04 | **MLOps Platform** | Experiment tracking, model registry, and CI/CD pipelines | Azure ML, MLflow, scikit-learn |
| 05 | **LLM Fine-Tuning** | Parameter-efficient fine-tuning with LoRA and QLoRA | Hugging Face PEFT, Transformers, bitsandbytes |
| 06 | **Responsible AI Toolkit** | Bias detection, fairness metrics, and model explainability | Fairlearn, SHAP, custom metrics |
| 07 | **AI Agent System** | Multi-agent orchestration with tool use, memory, and planning | OpenAI Function Calling, Cosmos DB, WebSocket |

## Architecture

```
XX-project-name/
├── src/
│   ├── api/          # FastAPI endpoints
│   ├── config/       # Settings and configuration
│   └── ...           # Domain-specific modules
├── tests/            # pytest test suite
├── Dockerfile        # Development container
├── Dockerfile.deploy # Production container for Azure (Azure Container Apps)
└── pyproject.toml    # Dependencies and tooling
```

## Azure Services

- **Azure Container Apps** — Serverless deployment with scale-to-zero
- **Azure Container Registry** — Private Docker image hosting
- **Azure OpenAI** — GPT-4o for RAG and agent reasoning
- **Azure ML Workspace** — Experiment tracking and model registry
- **Azure Cosmos DB** — Agent episodic memory storage
- **Azure Blob Storage** — Data pipeline artifacts and model files

## Local Development

```bash
cd XX-project-name
pip install -e ".[dev]"
uvicorn src.api.main:app --reload

# All services
docker-compose up --build

# Tests
pytest
```

## Deployment

```bash
az acr build --registry <acr-name> --image <project>:latest -f Dockerfile.deploy .
az containerapp create --name <app-name> --image <acr>.azurecr.io/<project>:latest
```

## Requirements

- Python 3.10+
- Docker
- Azure subscription
- Azure CLI
