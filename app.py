"""API FastAPI : prédiction du risque de défaut + explications SHAP (+ reformulation LLM en bonus).

Lancement : uvicorn app:app --port 8000   (documentation interactive : http://localhost:8000/docs)
Variables d'environnement : MODEL_URI (défaut models:/credit-risk@champion, ou dossier exporté + MODEL_REGISTRY_INFO),
MLFLOW_TRACKING_URI, PREDICTION_LOG (défaut logs/predictions.jsonl), LLM_ENABLED, LLM_TIMEOUT_S (défaut 8),
OLLAMA_URL, OLLAMA_MODEL.
"""
from __future__ import annotations

import logging
import os
import time
import warnings
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request

from credit_xai import config
from credit_xai.narrator import OllamaNarrator
from credit_xai.schema import CreditApplication, ExplanationResponse, HealthResponse, PredictionResponse
from credit_xai.service import CreditRiskService, PredictionLogger

warnings.filterwarnings("ignore", category=FutureWarning)
log = logging.getLogger("uvicorn.error")


def create_app(
    model_uri: str | None = None,
    tracking_uri: str | None = None,
    log_path: str | None = None,
    llm_enabled: bool | None = None,
    registry_info: str | None = None,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        uri = model_uri or os.getenv("MODEL_URI", config.MODEL_URI)
        service = CreditRiskService(uri, tracking_uri or os.getenv("MLFLOW_TRACKING_URI", config.TRACKING_URI),
                                    registry_info=registry_info)
        if not service.model_explainer_match:
            raise RuntimeError(f"Modèle et explainer incohérents, démarrage refusé : {service.checks}")
        app.state.service = service
        app.state.logger = PredictionLogger(
            log_path or os.getenv("PREDICTION_LOG", str(config.LOG_DIR / "predictions.jsonl"))
        )
        app.state.narrator = OllamaNarrator(enabled=llm_enabled)
        log.info("Modèle %s v%s (run %s) chargé, seuil %.3f", uri, service.model_version, service.run_id,
                 service.threshold)
        yield

    app = FastAPI(
        title="Crédit — prédiction explicable du risque de défaut",
        version="1.0.0",
        description="XGBoost + SHAP (TreeExplainer) servis depuis le registre MLflow.",
        lifespan=lifespan,
    )

    @app.middleware("http")
    async def timing(request: Request, call_next):
        start = time.perf_counter()
        response = await call_next(request)
        response.headers["X-Process-Time-ms"] = f"{(time.perf_counter() - start) * 1000:.2f}"
        return response

    @app.post("/predict", response_model=PredictionResponse)
    def predict(application: CreditApplication, request: Request) -> dict:
        """Probabilité de défaut, décision au seuil de coût, top-3 SHAP et SHAP complets."""
        start = time.perf_counter()
        data = application.model_dump()
        pred = request.app.state.service.predict(data)
        latency = (time.perf_counter() - start) * 1000
        request.app.state.logger.log(CreditRiskService.log_record(data, pred, "predict", latency))
        return pred

    @app.post("/explain/text", response_model=ExplanationResponse)
    def explain_text(application: CreditApplication, request: Request) -> dict:
        """Comme /predict, plus une phrase en français (LLM Ollama contrôlé, ou texte de secours déterministe)."""
        start = time.perf_counter()
        data = application.model_dump()
        pred = request.app.state.service.predict(data)
        narration = request.app.state.narrator.narrate(pred)
        latency = (time.perf_counter() - start) * 1000
        record = CreditRiskService.log_record(data, pred, "explain/text", latency)
        record["narration"] = narration.as_log()
        request.app.state.logger.log(record)
        return {**pred, "text": narration.text, "source": narration.source, "llm_model": narration.llm_model,
                "fidelity": narration.fidelity}

    @app.get("/health", response_model=HealthResponse)
    def health(request: Request) -> dict:
        s: CreditRiskService = request.app.state.service
        return {
            "status": "ok",
            "model_uri": s.model_uri,
            "model_version": s.model_version,
            "run_id": s.run_id,
            "threshold": s.threshold,
            "model_explainer_match": s.model_explainer_match,
            "checks": s.checks,
            "ollama": request.app.state.narrator.status(),
        }

    return app


app = create_app()
