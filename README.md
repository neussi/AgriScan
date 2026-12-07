# AgriScan

Application mobile et API REST de diagnostic des maladies des plantes par photo, de conseils agronomiques et de prédiction explicable du risque phytosanitaire (**Manioc, Maïs et Tomate**).

- **Formation :** Master 1 Data Science, Unité d'Enseignement : Projet (Université de Yaoundé I, 2026-2027)
- **Membres :**
  - DJUOMBESSY DJUOMBESSY Fortune Antoinette (`23U2814`)
  - NGUEYA PAMBI Audrey Viviane (`23U2996`)
- **Supervision :** Dr Hyppolite Tapamo

---

## Architecture du projet

```text
UE-PROJET/
├── backend/                  # API REST FastAPI + page web de test
│   ├── main.py               # Endpoints REST (/api/v1/*) et interface web (/)
│   ├── config.py             # Constantes, seuils (RG3) et couleurs de risque
│   ├── schemas.py            # Modèles Pydantic v2
│   ├── services/             # vision_service, risk_service, history_service (SQLite)
│   └── static/index.html     # Interface web responsive pour tester en direct
├── data/
│   ├── knowledge_base.json   # Base agronomique complète (10 classes)
│   ├── risk_agrometeo_dataset.csv
│   ├── vision_metadata.csv
│   └── vision_crops/         # 2 527 feuilles recadrées (split stratifié par image)
├── docs/
│   ├── AgriScan_Cahier_des_Charges.pdf / .tex
│   ├── AgriScan_Rapport_Final.pdf / .tex
│   └── logo_uy1.png
├── ml/
│   ├── 01_eda_prepare.py     # Audit, split stratifié sans fuite, recadrage, EDA
│   ├── 02_train_vision.py    # Entraînement & évaluation MobileNetV3-Small
│   └── 03_train_risk.py      # Comparaison Baseline / Arbre / Random Forest
├── mobile_flutter/           # Projet mobile Flutter (Android)
├── models/                   # Modèles entraînés (.pt, .torchscript.pt, .joblib)
├── reports/                  # Métriques JSON et 6 figures (matrices de confusion, EDA)
├── tests/test_api.py         # Tests automatisés pytest de l'API
└── requirements.txt          # Dépendances Python figées
```

---

## Résultats des modèles

| Module | Modèle retenu | Jeu de test | Exactitude | F1-macro | Détails clés |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Module 1 (Vision)** | MobileNetV3-Small (Transfer Learning) | 399 feuilles (10 classes) | **89,72 %** | **88,19 %** | `5,95 Mo`, `9,8 ms` CPU |
| **Module 3 (Risque)** | Forêt aléatoire (Random Forest) | 360 parcelles (3 niveaux) | **82,78 %** | **82,78 %** | `0` confusion Faible/Élevé |

---

## Installation et lancement rapide

### 1. Environnement Python
```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

### 2. Lancer le serveur API et la page web de test
```bash
.venv/bin/uvicorn backend.main:app --host 0.0.0.0 --port 8000
```

Ouvrez ensuite dans votre navigateur :
- **Interface web de test (photo + risque + fiches + historique) :** http://127.0.0.1:8000/
- **Documentation interactive Swagger :** http://127.0.0.1:8000/docs

### 3. Lancer les tests automatisés
```bash
.venv/bin/python -m pytest -v tests/test_api.py
```

### 4. Reproduire la chaîne Data Science (optionnel)
Les modèles sont déjà entraînés dans `models/`. Pour ré-exécuter toute la démarche scientifique :
```bash
.venv/bin/python ml/01_eda_prepare.py
.venv/bin/python ml/02_train_vision.py
.venv/bin/python ml/03_train_risk.py
```

### 5. Lancer l'application mobile Flutter
Sur une machine disposant du SDK Flutter :
```bash
cd mobile_flutter
flutter create . --platforms=android
flutter pub get
flutter run
```
Consultez [mobile_flutter/README.md](mobile_flutter/README.md) pour configurer l'adresse IP du serveur FastAPI (émulateur Android ou téléphone physique sur le même Wi-Fi).

---

## Endpoints principaux de l'API

| Méthode | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Page web de test AgriScan |
| `GET` | `/api/v1/health` | État du serveur et chargement des modèles |
| `POST` | `/api/v1/diagnose` | Diagnostic d'une feuille par photo (`multipart/form-data`, champ `file`) |
| `GET` | `/api/v1/diseases` | Catalogue des 10 fiches agronomiques (`?culture=Manioc\|Mais\|Tomate`) |
| `POST` | `/api/v1/risk/predict` | Prédiction du risque parcelle + explications en français |
| `GET` | `/api/v1/risk/options` | Valeurs exactes des listes déroulantes du formulaire |
| `GET` | `/api/v1/history` | Historique local SQLite des analyses |
| `DELETE` | `/api/v1/history/{id}` | Suppression d'une entrée d'historique |
| `DELETE` | `/api/v1/history` | Effacement complet de l'historique local |

> **Avertissement :** Les conseils proposés par AgriScan sont donnés à titre indicatif et ne remplacent pas l'avis d'un agronome, notamment avant l'utilisation d'un produit chimique.
