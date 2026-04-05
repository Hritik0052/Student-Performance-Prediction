from fastapi import APIRouter, HTTPException, Query

from app.core.config import ARTIFACTS_DIR
from app.schemas import HealthResponse, PredictRequest, PredictResponse
from app.services import predictor

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
def health():
    models = predictor.list_trained_models()
    return HealthResponse(
        status="ok" if models else "no_models",
        artifacts_dir=str(ARTIFACTS_DIR),
        models_loaded=models,
    )


@router.get("/models")
def models():
    return {"models": predictor.list_trained_models()}


@router.post("/predict", response_model=PredictResponse)
def predict(
    body: PredictRequest,
    model: str = Query(
        "random_forest",
        description="Name of a trained artifact (stem of .pkl under artifacts/)",
    ),
):
    available = predictor.list_trained_models()
    if not available:
        raise HTTPException(
            status_code=503,
            detail="No trained models found. Run: python -m ml.train --data AI-Data.csv",
        )
    if model not in available:
        raise HTTPException(
            status_code=404,
            detail=f"Model '{model}' not found. Available: {available}",
        )
    try:
        label, probs = predictor.predict(body, model)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    return PredictResponse(
        predicted_class=label, model=model, probabilities=probs
    )
