export interface DiseaseCard {
  class_key: string;
  culture: string;
  nom_fr: string;
  est_saine: boolean;
  origine: string;
  symptomes: string;
  prevention: string[];
  traitements_biologiques: string[];
  traitements_chimiques: string[];
  bonnes_pratiques: string[];
  avertissement: string;
}

export interface TopPrediction {
  class_key: string;
  nom_fr: string;
  culture: string;
  probabilite: number;
}

export interface DiagnosisResponse {
  id: number;
  culture: string;
  class_key: string;
  nom_fr: string;
  est_saine: boolean;
  confiance: number;
  incertain: boolean;
  message_confiance: string;
  top_predictions: TopPrediction[];
  fiche_agronomique: DiseaseCard;
  avertissement: string;
  latence_ms: number;
  created_at: string;
}

export interface RiskRequest {
  type_culture: "Manioc" | "Mais" | "Tomate";
  stade_croissance: "Semis" | "Croissance vegetative" | "Floraison" | "Fructification";
  localisation: "Zone forestiere humide" | "Hauts plateaux" | "Savane humide" | "Zone seche";
  saison: "Saison des pluies" | "Intersaison" | "Saison seche";
  temperature: number;
  humidite: number;
  pluviometrie: number;
  traitement_utilise: "Aucun" | "Biologique" | "Fongicide" | "Insecticide chimique";
  maladies_deja_observees: "Oui" | "Non";
  date_plantation: string;
}

export interface RiskResponse {
  id: number;
  type_culture: string;
  niveau_risque: string;
  niveau_risque_affichage: string;
  couleur_hex: string;
  probabilites: Record<string, number>;
  facteurs_explicatifs: string[];
  conseils_preventifs: string[];
  avertissement: string;
  latence_ms: number;
  created_at: string;
}

export interface HistoryItem {
  id: number;
  kind: "diagnosis" | "risk";
  culture: string;
  summary: string;
  level_or_confidence: string;
  payload: Record<string, unknown>;
  created_at: string;
}
