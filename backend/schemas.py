"""Schemas Pydantic v2 pour l'API REST AgriScan."""

from typing import Literal, Optional
from pydantic import BaseModel, Field


class DiseaseCard(BaseModel):
    class_key: str
    culture: str
    nom_fr: str
    est_saine: bool
    origine: str
    symptomes: str
    prevention: list[str]
    traitements_biologiques: list[str]
    traitements_chimiques: list[str]
    bonnes_pratiques: list[str]
    avertissement: str


class TopPrediction(BaseModel):
    class_key: str
    nom_fr: str
    culture: str
    probabilite: float


class DiagnosisResponse(BaseModel):
    id: int
    culture: str
    class_key: str
    nom_fr: str
    est_saine: bool
    confiance: float = Field(..., ge=0.0, le=1.0)
    incertain: bool
    message_confiance: str
    top_predictions: list[TopPrediction]
    fiche_agronomique: DiseaseCard
    avertissement: str
    latence_ms: float
    created_at: str


class RiskRequest(BaseModel):
    type_culture: Literal["Manioc", "Mais", "Tomate"]
    stade_croissance: Literal["Semis", "Croissance vegetative", "Floraison", "Fructification"]
    localisation: Literal["Zone forestiere humide", "Hauts plateaux", "Savane humide", "Zone seche"]
    saison: Literal["Saison des pluies", "Intersaison", "Saison seche"]
    temperature: float = Field(..., ge=5.0, le=50.0, description="Temperature moyenne en degres C")
    humidite: float = Field(..., ge=5.0, le=100.0, description="Humidite relative en %")
    pluviometrie: float = Field(..., ge=0.0, le=500.0, description="Pluviometrie recente en mm")
    traitement_utilise: Literal["Aucun", "Biologique", "Fongicide", "Insecticide chimique"]
    maladies_deja_observees: Literal["Oui", "Non"]
    date_plantation: str = Field(..., pattern=r"^\d{4}-\d{2}-\d{2}$", description="Format AAAA-MM-JJ")


class RiskResponse(BaseModel):
    id: int
    type_culture: str
    niveau_risque: str
    niveau_risque_affichage: str
    couleur_hex: str
    probabilites: dict[str, float]
    facteurs_explicatifs: list[str]
    conseils_preventifs: list[str]
    avertissement: str
    latence_ms: float
    created_at: str


class HistoryItem(BaseModel):
    id: int
    kind: Literal["diagnosis", "risk"]
    culture: str
    summary: str
    level_or_confidence: str
    payload: dict
    created_at: str


class HealthResponse(BaseModel):
    status: str
    version: str
    vision_model_loaded: bool
    risk_model_loaded: bool
    num_disease_cards: int
