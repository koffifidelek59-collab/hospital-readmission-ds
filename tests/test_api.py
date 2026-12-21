"""Tests of the scoring API against the expected answers of the joint test T1 to T7 (run: pytest -q)."""
import json
from pathlib import Path

from fastapi.testclient import TestClient

from app.main import app

ROOT = Path(__file__).resolve().parents[1]
T = ROOT / "package" / "T1_T7_test_inputs"
client = TestClient(app)


def send(name):
    return client.post("/predict", json=json.loads((T / name).read_text()))


def test_health():
    r = client.get("/health").json()
    assert r["status"] == "ok" and r["threshold"] == 0.16 and r["model_version"] == "readmission-ds-v1.2-final"


def test_t1_happy_path_and_display():
    r = send("T1_happy_path.json")
    assert r.status_code == 200
    d = r.json()
    assert d["probability_readmit_30d"] == 0.1044 and d["predicted_class"] == 0 and d["risk_percent"] == 10.4
    assert d["display_text"] == ("Estimated 30-day readmission risk: 10.4%. Below the follow-up threshold (16%). "
                                 "Average for all discharges: 11.4%.")
    assert d["disclaimer"]


def test_t2_t3_t4_refused():
    assert send("T2_missing_diag_1.json").json()["errors"] == ["missing field: diag_1"]
    assert any("expired/hospice" in e for e in send("T3_out_of_scope_disposition_11.json").json()["errors"])
    r = send("T4_wrong_type_number_inpatient.json")
    assert r.status_code == 422 and "number_inpatient must be a number" in r.json()["errors"]


def test_t5_defaults_and_display_cases():
    assert send("T5_required_fields_only.json").json()["risk_percent"] == 11.0
    d1 = send("D1_above_threshold_display.json").json()
    assert d1["predicted_class"] == 1 and "consider for follow-up" in d1["display"]["decision"]
    d2 = send("D2_near_threshold_rounding.json").json()
    assert d2["predicted_class"] == 0 and d2["risk_percent"] == 15.9
