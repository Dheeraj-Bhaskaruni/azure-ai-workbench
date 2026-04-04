FROM python:3.11-slim

WORKDIR /app

COPY azure_ml_platform/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY azure_ml_platform/ azure_ml_platform/

EXPOSE 9000
CMD ["uvicorn", "azure_ml_platform.gateway.app:app", "--host", "0.0.0.0", "--port", "9000"]
