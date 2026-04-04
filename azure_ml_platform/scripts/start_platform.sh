#!/bin/bash
##############################################################################
# Azure ML Platform — Start all services locally
# Usage: bash platform/scripts/start_platform.sh
##############################################################################

set -e
ROOT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
echo "=== Azure ML Platform ==="
echo "Root: $ROOT_DIR"

# Colors
GREEN='\033[0;32m'
BLUE='\033[0;34m'
NC='\033[0m'

cleanup() {
    echo -e "\n${BLUE}Shutting down all services...${NC}"
    kill $(jobs -p) 2>/dev/null || true
    wait 2>/dev/null
    echo "All services stopped."
}
trap cleanup EXIT

# Start Data Pipeline (port 8001)
echo -e "${GREEN}Starting Data Pipeline on :8001${NC}"
cd "$ROOT_DIR/01-llm-data-pipeline"
API_PORT=8001 uvicorn src.api.main:app --host 0.0.0.0 --port 8001 --log-level warning &
sleep 1

# Start RAG Assistant (port 8080)
echo -e "${GREEN}Starting RAG Assistant on :8080${NC}"
cd "$ROOT_DIR/02-rag-product-assistant"
uvicorn src.api.app:app --host 0.0.0.0 --port 8080 --log-level warning &
sleep 1

# Start MLOps Platform (port 8002)
echo -e "${GREEN}Starting MLOps Platform on :8002${NC}"
cd "$ROOT_DIR/04-mlops-platform"
API_PORT=8002 uvicorn src.api.main:app --host 0.0.0.0 --port 8002 --log-level warning &
sleep 1

# Start Gateway (port 9000)
echo -e "${GREEN}Starting API Gateway on :9000${NC}"
cd "$ROOT_DIR"
DATA_PIPELINE_URL=http://localhost:8001 \
RAG_ASSISTANT_URL=http://localhost:8080 \
MLOPS_PLATFORM_URL=http://localhost:8002 \
MODEL_SERVING_URL=http://localhost:8003 \
uvicorn platform.gateway.app:app --host 0.0.0.0 --port 9000 --log-level warning &
sleep 1

echo ""
echo "========================================="
echo "  Azure ML Platform is running!"
echo "========================================="
echo ""
echo "  Gateway Dashboard:  http://localhost:9000"
echo "  Data Pipeline:      http://localhost:8001/docs"
echo "  RAG Assistant:      http://localhost:8080/docs"
echo "  MLOps Platform:     http://localhost:8002/docs"
echo ""
echo "  Press Ctrl+C to stop all services"
echo ""

wait
