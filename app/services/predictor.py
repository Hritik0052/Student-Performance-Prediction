from __future__ import annotations

import joblib

from app.core.config import ARTIFACTS_DIR
from app.schemas import PredictRequest
from ml.pipeline_factory import dataframe_from_features

_cache: dict[str, dict] = {}


def list_trained_models() -> list[str]:
    if not ARTIFACTS_DIR.is_dir():
        return []
    return sorted(p.stem for p in ARTIFACTS_DIR.glob("*.pkl"))


def load_artifact(model_name: str) -> dict:
    if model_name in _cache:
        return _cache[model_name]
    path = ARTIFACTS_DIR / f"{model_name}.pkl"
    if not path.is_file():
        raise FileNotFoundError(str(path))
    _cache[model_name] = joblib.load(path)
    return _cache[model_name]


def predict(request: PredictRequest, model_name: str) -> tuple[str, dict[str, float] | None]:
    artifact = load_artifact(model_name)
    X = dataframe_from_features(
        raised_hands=request.raised_hands,
        visited_resources=request.visited_resources,
        discussion=request.discussion,
        student_absence_days=request.student_absence_days,
    )
    pipe = artifact["pipeline"]
    le = artifact["target_encoder"]
    pred_enc = pipe.predict(X)
    label = le.inverse_transform(pred_enc)[0]

    probabilities = None
    if hasattr(pipe, "predict_proba"):
        proba = pipe.predict_proba(X)[0]
        classes = pipe.classes_
        labels = le.inverse_transform(classes)
        probabilities = {str(lab): float(p) for lab, p in zip(labels, proba)}

    return str(label), probabilities
