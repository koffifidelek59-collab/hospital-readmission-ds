"""Scoring API of the final team model readmission-ds-v1.2-final (AMDOR Analytics, Data Science track).

It serves the official hand-off package package/DS_handoff_v1.2_final/ exactly as AI Engineering does: one request in,
the contract response out (risk to one decimal, decision line, reference rate, disclaimer), the threshold read from
model_config.json. Learning and research prototype, not a clinical decision tool.

    uvicorn app.main:app --reload          then open http://127.0.0.1:8000/docs
    GET  /health     status, model version, threshold
    POST /predict    one encounter (JSON) -> 200 with the response, or 422 with the errors
"""
import sys
from pathlib import Path

from fastapi import Body, FastAPI
from fastapi.responses import JSONResponse

# ==============================================================================
# @title 1. Load the official package once
# Why: the API must give exactly the answers of the package that was tested with AI Engineering (T1 to T7).
# ==============================================================================
PKG = Path(__file__).resolve().parents[1] / "package" / "DS_handoff_v1.2_final"
sys.path.insert(0, str(PKG))
import predict as P                                             # noqa: E402  loads the model file and the config

app = FastAPI(title="Hospital Readmission Risk: team model readmission-ds-v1.2-final", version="1.2.0")


# ==============================================================================
# @title 2. Routes
# ==============================================================================
@app.get("/health")
def health():
    """Liveness check with the model version and the threshold read from the config."""
    cfg = P.load_config()
    return {"status": "ok", "model_version": cfg["model_version"], "threshold": cfg["threshold"]}


@app.post("/predict")
def predict(request: dict = Body(..., examples=[P.json.loads((PKG / "sample_request.json").read_text())])):
    """One encounter -> the contract response; invalid requests get 422 with every error found."""
    answer = P.predict(request, config=P.load_config())        # the config is re-read: a threshold change needs no restart
    return JSONResponse(answer, status_code=200 if answer["ok"] else 422)
