"""Service de prediction du risque phytosanitaire (Module 3)."""

import time
from datetime import datetime

import joblib
import pandas as pd

from backend.config import (
    AGRONOMIC_DISCLAIMER,
    RISK_COLORS,
    RISK_LABELS_DISPLAY,
    RISK_MODEL_PATH,
)


class RiskService:
    def __init__(self) -> None:
        self.model = joblib.load(RISK_MODEL_PATH)

    @staticmethod
    def _explain_factors(data: dict) -> list[str]:
        reasons = []
        if data["humidite"] >= 78:
            reasons.append(f"Humidité élevée ({data['humidite']} %), très favorable aux maladies fongiques.")
        elif data["humidite"] >= 68:
            reasons.append(f"Humidité modérément élevée ({data['humidite']} %), à surveiller.")

        if data["pluviometrie"] >= 60:
            reasons.append(f"Forte pluviométrie ({data['pluviometrie']} mm), favorisant la propagation des spores.")
        elif data["pluviometrie"] >= 35:
            reasons.append(f"Pluviométrie notable ({data['pluviometrie']} mm) maintenant le feuillage humide.")

        if data["maladies_deja_observees"] == "Oui":
            reasons.append("Maladies déjà observées sur la parcelle, augmentant le risque de récidive.")

        if data["saison"] == "Saison des pluies":
            reasons.append("Saison des pluies propice au développement rapide des pathogènes foliaires.")

        if data["traitement_utilise"] == "Aucun":
            reasons.append("Aucun traitement préventif appliqué actuellement sur la parcelle.")
        else:
            reasons.append(f"Protection en place ({data['traitement_utilise'].lower()}), limitant l'exposition.")

        if data["type_culture"] == "Tomate" and data["humidite"] >= 70:
            reasons.append("La tomate est particulièrement sensible au mildiou et aux taches brunes par temps humide.")

        if not reasons:
            reasons.append("Conditions climatiques et culturales globalement stables et peu favorables aux maladies.")
        return reasons[:4]

    @staticmethod
    def _preventive_advice(level: str, culture: str) -> list[str]:
        if level == "Risque Eleve":
            return [
                f"Inspecter attentivement les feuilles de {culture.lower()} tous les 2 jours.",
                "Retirer immédiatement toute feuille présentant les premières taches ou signes de flétrissement.",
                "Éviter d'arroser le feuillage et améliorer le drainage de la parcelle.",
                "Consulter un agronome pour envisager une protection préventive adaptée (biologique ou homologuée).",
            ]
        if level == "Risque Moyen":
            return [
                f"Effectuer une visite de surveillance hebdomadaire sur la parcelle de {culture.lower()}.",
                "Maintenir un bon désherbage et une bonne aération entre les plants.",
                "Préparer une mesure préventive naturelle si la pluie ou l'humidité persistent.",
            ]
        return [
            "Continuer les bonnes pratiques culturales habituelles (désherbage, arrosage au pied).",
            "Réévaluer le risque en cas de changement météo important ou d'apparition de symptômes.",
        ]

    def predict(self, payload: dict) -> dict:
        t0 = time.perf_counter()
        try:
            dt = datetime.strptime(payload["date_plantation"], "%Y-%m-%d")
            mois_plantation = dt.month
        except ValueError as exc:
            raise ValueError("Format de date_plantation invalide (attendu AAAA-MM-JJ).") from exc

        row = {
            "type_culture": payload["type_culture"],
            "stade_croissance": payload["stade_croissance"],
            "localisation": payload["localisation"],
            "saison": payload["saison"],
            "traitement_utilise": payload["traitement_utilise"],
            "maladies_deja_observees": payload["maladies_deja_observees"],
            "temperature": float(payload["temperature"]),
            "humidite": float(payload["humidite"]),
            "pluviometrie": float(payload["pluviometrie"]),
            "mois_plantation": int(mois_plantation),
        }

        df = pd.DataFrame([row])
        pred_label = str(self.model.predict(df)[0])
        proba_arr = self.model.predict_proba(df)[0]
        classes = list(self.model.classes_)
        probas = {RISK_LABELS_DISPLAY.get(c, c): round(float(p), 4) for c, p in zip(classes, proba_arr)}

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "type_culture": payload["type_culture"],
            "niveau_risque": pred_label,
            "niveau_risque_affichage": RISK_LABELS_DISPLAY.get(pred_label, pred_label),
            "couleur_hex": RISK_COLORS.get(pred_label, "#1B5E3F"),
            "probabilites": probas,
            "facteurs_explicatifs": self._explain_factors(payload),
            "conseils_preventifs": self._preventive_advice(pred_label, payload["type_culture"]),
            "avertissement": AGRONOMIC_DISCLAIMER,
            "latence_ms": latency_ms,
        }

    @staticmethod
    def get_form_options() -> dict:
        return {
            "type_culture": ["Manioc", "Mais", "Tomate"],
            "stade_croissance": ["Semis", "Croissance vegetative", "Floraison", "Fructification"],
            "localisation": ["Zone forestiere humide", "Hauts plateaux", "Savane humide", "Zone seche"],
            "saison": ["Saison des pluies", "Intersaison", "Saison seche"],
            "traitement_utilise": ["Aucun", "Biologique", "Fongicide", "Insecticide chimique"],
            "maladies_deja_observees": ["Non", "Oui"],
        }
