# --- Stage 1: Builder ---
FROM python:3.11-slim AS builder

WORKDIR /app

RUN apt-get update && \
    apt-get install -y --no-install-recommends gcc g++ && \
    rm -rf /var/lib/apt/lists/*

COPY pyproject.toml ./
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir --prefix=/install .

COPY . .

# --- Stage 2: Runtime ---
FROM python:3.11-slim AS runtime

WORKDIR /app

RUN apt-get update && \
    apt-get install -y --no-install-recommends curl && \
    rm -rf /var/lib/apt/lists/* && \
    groupadd -r appuser && useradd -r -g appuser appuser

COPY --from=builder /install /usr/local
COPY --from=builder /app /app

RUN mkdir -p /app/data /app/reports && \
    chown -R appuser:appuser /app

USER appuser

EXPOSE 8000 8501

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    RAI_HOST=0.0.0.0 \
    RAI_PORT=8000

# Start both API and dashboard
CMD ["sh", "-c", "uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --workers ${RAI_WORKERS:-4} & streamlit run src/dashboard/app.py --server.port 8501 --server.headless true --server.address 0.0.0.0 & wait"]
