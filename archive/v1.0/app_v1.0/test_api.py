"""Tests of the readmission API.   Run from the project folder:  pytest -q"""
import sys
from pathlib import Path

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.main import app, THRESHOLD  # noqa: E402

client = TestClient(app)
ENC = {"age": "[70-80)", "admission_type_id": 1, "discharge_disposition_id": 3, "admission_source_id": 7,
       "time_in_hospital": 8, "medical_specialty": "InternalMedicine", "num_lab_procedures": 60, "num_procedures": 1,
       "num_medications": 24, "number_outpatient": 1, "number_emergency": 2, "number_inpatient": 3, "diag_1": "428",
       "diag_2": "250.02", "diag_3": "403", "number_diagnoses": 9, "insulin": "Up", "change": "Ch", "diabetesMed": "Yes"}


def test_health():
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_schema_lists_contract():
    j = client.get("/schema").json()
    assert "inputs" in j and j["threshold"] == THRESHOLD and 11 in j["out_of_scope_discharge_codes"]


def test_valid_prediction():
    j = client.post("/predict", json=ENC).json()
    assert 0 <= j["probability"] <= 1
    assert j["predicted_class"] == int(j["probability"] >= THRESHOLD)
    assert len(j["top_factors"]) == 3 and "not a diagnosis" in j["disclaimer"]


def test_more_prior_stays_raise_the_estimate():
    low = client.post("/predict", json={**ENC, "number_inpatient": 0}).json()["probability"]
    high = client.post("/predict", json={**ENC, "number_inpatient": 5}).json()["probability"]
    assert high > low


def test_invalid_inputs_are_rejected():
    assert client.post("/predict", json={**ENC, "time_in_hospital": 30}).status_code == 422
    assert client.post("/predict", json={**ENC, "diag_1": "heart"}).status_code == 422
    assert client.post("/predict", json={**ENC, "age": "75"}).status_code == 422
    assert client.post("/predict", json={**ENC, "other_diabetes_drugs": {"aspirin": "Up"}}).status_code == 422


def test_out_of_scope_discharge_is_rejected():
    for code in (11, 13, 14, 19, 20, 21):
        assert client.post("/predict", json={**ENC, "discharge_disposition_id": code}).status_code == 422
