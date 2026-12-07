"""API REST FastAPI pour l'application mobile AgriScan."""

import json
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from backend.config import ALLOWED_IMAGE_TYPES, MAX_IMAGE_BYTES, PROJECT_ROOT, REPORTS_DIR
from backend.schemas import (
    DiagnosisResponse,
    DiseaseCard,
    HealthResponse,
    HistoryItem,
    RiskRequest,
    RiskResponse,
)
from backend.services.history_service import HistoryService
from backend.services.risk_service import RiskService
from backend.services.vision_service import VisionService

vision_service: Optional[VisionService] = None
risk_service: Optional[RiskService] = None
history_service: Optional[HistoryService] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global vision_service, risk_service, history_service
    vision_service = VisionService()
    risk_service = RiskService()
    history_service = HistoryService()
    yield


app = FastAPI(
    title="AgriScan API",
    description=(
        "API REST de diagnostic des maladies des plantes par photo (Manioc, Mais, Tomate), "
        "de conseils agronomiques et de prediction explicable du risque phytosanitaire."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", include_in_schema=False)
def serve_web_app():
    return FileResponse(PROJECT_ROOT / "backend" / "static" / "index.html")


@app.get("/api/v1/health", response_model=HealthResponse, tags=["Systeme"])
def health_check():
    return {
        "status": "ok",
        "version": app.version,
        "vision_model_loaded": vision_service is not None and vision_service.model is not None,
        "risk_model_loaded": risk_service is not None and risk_service.model is not None,
        "num_disease_cards": len(vision_service.list_cards()) if vision_service else 0,
    }


@app.post("/api/v1/diagnose", response_model=DiagnosisResponse, tags=["Module 1 - Diagnostic"])
async def diagnose_leaf(file: UploadFile = File(...)):
    if file.content_type and file.content_type.lower() not in ALLOWED_IMAGE_TYPES:
        raise HTTPException(
            status_code=400,
            detail="Format d'image non supporte. Utilisez JPG, PNG ou WEBP.",
        )

    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Le fichier envoye est vide.")
    if len(image_bytes) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="Image trop volumineuse (maximum 10 Mo).")

    try:
        result = vision_service.predict(image_bytes)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    item_id, created_at = history_service.add_entry(
        kind="diagnosis",
        culture=result["culture"],
        summary=result["nom_fr"],
        level_or_confidence=f"{result['confiance'] * 100:.1f} %",
        payload=result,
    )
    return {**result, "id": item_id, "created_at": created_at}


@app.get("/api/v1/diseases", response_model=list[DiseaseCard], tags=["Module 2 - Fiches maladies"])
def list_diseases(culture: Optional[str] = Query(default=None, description="Filtrer par Manioc, Mais ou Tomate")):
    return vision_service.list_cards(culture=culture)


@app.get("/api/v1/diseases/{class_key}", response_model=DiseaseCard, tags=["Module 2 - Fiches maladies"])
def get_disease(class_key: str):
    if class_key not in vision_service.knowledge_base["classes"]:
        raise HTTPException(status_code=404, detail=f"Fiche introuvable pour '{class_key}'.")
    return vision_service.get_card(class_key)


@app.post("/api/v1/risk/predict", response_model=RiskResponse, tags=["Module 3 - Prediction du risque"])
def predict_risk(payload: RiskRequest):
    try:
        result = risk_service.predict(payload.model_dump())
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    item_id, created_at = history_service.add_entry(
        kind="risk",
        culture=result["type_culture"],
        summary=result["niveau_risque_affichage"],
        level_or_confidence=result["niveau_risque_affichage"],
        payload={**result, "inputs": payload.model_dump()},
    )
    return {**result, "id": item_id, "created_at": created_at}


@app.get("/api/v1/risk/options", tags=["Module 3 - Prediction du risque"])
def get_risk_options():
    return risk_service.get_form_options()


@app.get("/api/v1/history", response_model=list[HistoryItem], tags=["Historique"])
def list_history(
    culture: Optional[str] = Query(default=None),
    kind: Optional[str] = Query(default=None, pattern="^(diagnosis|risk)$"),
    limit: int = Query(default=50, ge=1, le=200),
):
    return history_service.list_entries(culture=culture, kind=kind, limit=limit)


@app.delete("/api/v1/history/{item_id}", tags=["Historique"])
def delete_history_item(item_id: int):
    deleted = history_service.delete_entry(item_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Entree d'historique introuvable.")
    return {"deleted": True, "id": item_id}


@app.delete("/api/v1/history", tags=["Historique"])
def clear_history():
    count = history_service.clear_all()
    return {"deleted_count": count}


@app.get("/api/v1/metrics", tags=["Evaluation scientifique"])
def get_model_metrics():
    out = {}
    for key, fname in (("vision", "vision_metrics.json"), ("risk", "risk_metrics.json")):
        p = REPORTS_DIR / fname
        if p.exists():
            with open(p, "r", encoding="utf-8") as f:
                out[key] = json.load(f)
    return out
