from typing import Literal

from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    raised_hands: int = Field(..., ge=0, description="Times the student raised hands")
    visited_resources: int = Field(
        ..., ge=0, description="How often course resources were visited"
    )
    discussion: int = Field(..., ge=0, description="Participation in discussions")
    student_absence_days: Literal["Under-7", "Above-7"]


class PredictResponse(BaseModel):
    predicted_class: str = Field(..., description="Predicted performance class (H, M, L)")
    model: str
    probabilities: dict[str, float] | None = None


class HealthResponse(BaseModel):
    status: str
    artifacts_dir: str
    models_loaded: list[str]
