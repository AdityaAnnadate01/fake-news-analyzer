"""FastAPI app.   Run:  uvicorn app.main:app --reload   then open /docs"""
from fastapi import FastAPI, HTTPException

from app import config
from app.predictor import ModelNotFoundError, predict
from app.schemas import PredictRequest, PredictResponse

app = FastAPI(
    title="Fake News Analyzer",
    version="0.1.0",
    description=(
        "Estimates whether an article's text resembles articles labelled fake or real "
        "in the training data. It does NOT fact-check."
    ),
)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_available": config.MODEL_PATH.exists()}


@app.post("/predict", response_model=PredictResponse)
def predict_endpoint(req: PredictRequest):
    # Plain `def` (not async): prediction is CPU work, FastAPI runs it in a thread pool.
    try:
        return predict(req.text, explain=req.explain)
    except ValueError as exc:  # e.g. text too short
        raise HTTPException(status_code=422, detail=str(exc))
    except ModelNotFoundError as exc:  # service is up but not trained yet
        raise HTTPException(status_code=503, detail=str(exc))
