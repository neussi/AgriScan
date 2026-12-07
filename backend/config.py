"""Configuration centrale du backend REST AgriScan."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

VISION_MODEL_PATH = MODELS_DIR / "agriscan_vision_mobilenetv3.pt"
RISK_MODEL_PATH = MODELS_DIR / "agriscan_risk_model.joblib"
KNOWLEDGE_BASE_PATH = DATA_DIR / "knowledge_base.json"
HISTORY_DB_PATH = DATA_DIR / "agriscan_history.db"

# Regle RG3 : seuil minimal de confiance pour un diagnostic photo fiable
CONFIDENCE_THRESHOLD = 0.55

# Limite d'upload photo (10 Mo)
MAX_IMAGE_BYTES = 10 * 1024 * 1024
ALLOWED_IMAGE_TYPES = {"image/jpeg", "image/jpg", "image/png", "image/webp"}

# Code couleur fixe du cahier des charges (section 3.4)
RISK_COLORS = {
    "Risque Faible": "#1B5E3F",
    "Risque Moyen": "#D99126",
    "Risque Eleve": "#C0392B",
}

RISK_LABELS_DISPLAY = {
    "Risque Faible": "Risque Faible",
    "Risque Moyen": "Risque Moyen",
    "Risque Eleve": "Risque Élevé",
}

AGRONOMIC_DISCLAIMER = (
    "Les conseils proposés par AgriScan sont donnés à titre indicatif. "
    "Ils ne remplacent pas l'avis d'un agronome, notamment avant l'utilisation d'un produit chimique."
)
