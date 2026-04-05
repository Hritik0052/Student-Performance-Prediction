from fastapi import FastAPI

from app.routers.predict import router as predict_router

app = FastAPI(
    title="Student Performance Prediction API",
    version="1.0.0",
    description="Predict student performance class (H/M/L) using trained sklearn pipelines.",
)

app.include_router(predict_router, prefix="/api/v1", tags=["prediction"])


@app.get("/")
def root():
    return {
        "message": "Student Performance Prediction API",
        "docs": "/docs",
        "health": "/api/v1/health",
    }
