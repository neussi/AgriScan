"""Suite de tests automatises pour l'API REST AgriScan."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.main import app

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_web_page_served(client):
    res = client.get("/")
    assert res.status_code == 200
    assert "AgriScan" in res.text


def test_health_endpoint(client):
    res = client.get("/api/v1/health")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "ok"
    assert data["vision_model_loaded"] is True
    assert data["risk_model_loaded"] is True
    assert data["num_disease_cards"] == 10


def test_list_and_filter_diseases(client):
    res_all = client.get("/api/v1/diseases")
    assert res_all.status_code == 200
    assert len(res_all.json()) == 10

    res_tom = client.get("/api/v1/diseases?culture=Tomate")
    assert res_tom.status_code == 200
    assert len(res_tom.json()) == 3


def test_diagnose_real_leaf_image(client):
    sample = next((PROJECT_ROOT / "data" / "vision_crops" / "test" / "Cassava Mosaic").glob("*.jpg"))
    with open(sample, "rb") as f:
        res = client.post("/api/v1/diagnose", files={"file": (sample.name, f, "image/jpeg")})
    assert res.status_code == 200
    data = res.json()
    assert data["culture"] in ("Manioc", "Mais", "Tomate")
    assert 0.0 <= data["confiance"] <= 1.0
    assert len(data["top_predictions"]) == 3
    assert "avertissement" in data
    assert data["latence_ms"] < 5000


def test_diagnose_rejects_invalid_file(client):
    res = client.post("/api/v1/diagnose", files={"file": ("bad.txt", b"not an image", "text/plain")})
    assert res.status_code == 400


def test_risk_prediction_high_and_low(client):
    high_payload = {
        "type_culture": "Tomate",
        "stade_croissance": "Floraison",
        "localisation": "Zone forestiere humide",
        "saison": "Saison des pluies",
        "temperature": 24.0,
        "humidite": 90.0,
        "pluviometrie": 110.0,
        "traitement_utilise": "Aucun",
        "maladies_deja_observees": "Oui",
        "date_plantation": "2026-08-15",
    }
    res_high = client.post("/api/v1/risk/predict", json=high_payload)
    assert res_high.status_code == 200
    d_high = res_high.json()
    assert d_high["niveau_risque"] == "Risque Eleve"
    assert d_high["couleur_hex"] == "#C0392B"
    assert len(d_high["facteurs_explicatifs"]) >= 1

    low_payload = {
        "type_culture": "Manioc",
        "stade_croissance": "Semis",
        "localisation": "Zone seche",
        "saison": "Saison seche",
        "temperature": 33.0,
        "humidite": 35.0,
        "pluviometrie": 5.0,
        "traitement_utilise": "Fongicide",
        "maladies_deja_observees": "Non",
        "date_plantation": "2026-01-10",
    }
    res_low = client.post("/api/v1/risk/predict", json=low_payload)
    assert res_low.status_code == 200
    d_low = res_low.json()
    assert d_low["niveau_risque"] == "Risque Faible"
    assert d_low["couleur_hex"] == "#1B5E3F"


def test_history_crud(client):
    res = client.get("/api/v1/history")
    assert res.status_code == 200
    items = res.json()
    assert len(items) >= 1

    first_id = items[0]["id"]
    del_one = client.delete(f"/api/v1/history/{first_id}")
    assert del_one.status_code == 200
    assert del_one.json()["deleted"] is True

    del_all = client.delete("/api/v1/history")
    assert del_all.status_code == 200
    assert len(client.get("/api/v1/history").json()) == 0
