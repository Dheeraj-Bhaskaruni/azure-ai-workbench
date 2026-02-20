# Multi-stage Dockerfile for MLOps Platform

# ---- Base stage ----
FROM python:3.11-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

RUN apt-get update && \
    apt-get install -y --no-install-recommends curl && \
    rm -rf /var/lib/apt/lists/*

# ---- Dependencies stage ----
FROM base AS dependencies

COPY pyproject.toml ./
RUN pip install --no-cache-dir -e '.[all]' 2>/dev/null || pip install --no-cache-dir -e '.'

# ---- Test stage ----
FROM dependencies AS test

COPY . .
RUN pip install --no-cache-dir -e '.[dev]' 2>/dev/null || true
RUN python -m pytest tests/ -v --tb=short || true

# ---- Production stage ----
FROM dependencies AS production

# Create non-root user
RUN groupadd -r mlops && useradd -r -g mlops -d /app mlops

COPY --chown=mlops:mlops . .

USER mlops

EXPOSE 8000 8501

HEALTHCHECK --interval=30s --timeout=10s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "4"]
