# syntax=docker/dockerfile:1
# Image de l'API « crédit explicable », en deux étapes :
#   1. build : entraîne le modèle (train.py → registre MLflow SQLite local à l'étape) puis exporte le champion
#      (pyfunc = pipeline + TreeExplainer liés, + registry_info.json) avec scripts/export_model.py ;
#   2. api   : uniquement l'API et le modèle exporté — ni mlflow.db, ni données, ni dépendances d'entraînement.
# Construction : docker build -t credit-xai-api .      Lancement : docker run -p 8000:8000 credit-xai-api

# --------------------------------------------------------------------------- 1. entraînement + export
FROM python:3.11-slim AS build
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PYTHONUNBUFFERED=1 MLFLOW_DISABLE_AGENT_HINT=1
WORKDIR /build
COPY requirements.txt .
# Evidently ne sert qu'aux rapports de monitoring : inutile pour entraîner
RUN grep -v '^evidently' requirements.txt > requirements-train.txt \
 && pip install -r requirements-train.txt
COPY train.py ./
COPY credit_xai ./credit_xai
COPY scripts/export_model.py ./scripts/
# Données German Credit téléchargées depuis OpenML pendant la construction (graine fixe → modèle reproductible)
RUN python train.py && python scripts/export_model.py --dst /model_store

# --------------------------------------------------------------------------- 2. API seule
FROM python:3.11-slim AS api
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    MLFLOW_DISABLE_AGENT_HINT=1 NUMBA_CACHE_DIR=/tmp/numba
WORKDIR /app
COPY requirements-api.txt .
RUN pip install -r requirements-api.txt \
 && useradd --create-home --uid 1000 app \
 && mkdir -p /app/logs && chown app /app/logs
COPY app.py ./
COPY credit_xai ./credit_xai
COPY --from=build /model_store ./model_store

# Modèle exporté (pas de registre) ; LLM désactivé par défaut (OLLAMA_URL + LLM_ENABLED=1 pour l'activer)
ENV MODEL_URI=/app/model_store/model \
    MODEL_REGISTRY_INFO=/app/model_store/registry_info.json \
    PREDICTION_LOG=/app/logs/predictions.jsonl \
    LLM_ENABLED=0
USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
  CMD python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/health', timeout=4)"
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
