"""
Etape 3 : Construction du jeu de donnees agro-meteorologique et entrainement
du module de prediction du risque phytosanitaire (Module 3).

Couvre les 9 variables exactes du cahier des charges AgriScan :
1. type_culture (Manioc, Mais, Tomate)
2. stade_croissance (Semis, Croissance vegetative, Floraison, Fructification)
3. localisation (Zone forestiere humide, Hauts plateaux, Savane humide, Zone seche)
4. saison (Saison des pluies, Saison seche, Intersaison)
5. temperature (degres C)
6. humidite (%)
7. pluviometrie (mm sur 7 jours)
8. traitement_utilise (Aucun, Biologique, Fongicide, Insecticide chimique)
9. maladies_deja_observees (Oui, Non)
+ date_plantation (convertie en mois_plantation / age_cycle_jours)

Compare rigoureusement :
- Baseline (classe majoritaire)
- Arbre de decision (DecisionTreeClassifier)
- Foret aleatoire (RandomForestClassifier)
avec split stratifie 70/15/15, validation croisee 5-fold, matrice de confusion,
importance des variables et moteur d'explication en francais simple.
"""

import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier, export_text

RANDOM_STATE = 42
PROJECT_ROOT = Path("/home/npe-tech/Documents/DATA-REVISION/UE-PROJET")
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
FIG_DIR = PROJECT_ROOT / "reports" / "figures"
DATA_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

RISK_LABELS = ["Risque Faible", "Risque Moyen", "Risque Eleve"]


def generate_agronomic_dataset(n_samples: int = 2400, seed: int = RANDOM_STATE) -> pd.DataFrame:
    """
    Genere un jeu de donnees agro-meteorologique realiste encadre par des regles
    epidemiologiques documentees (humidite, pluviometrie, temperature, antecedents,
    sensibilite culturale et protection) avec variabilite naturelle de terrain.
    """
    rng = np.random.default_rng(seed)

    cultures = rng.choice(["Manioc", "Mais", "Tomate"], size=n_samples, p=[0.33, 0.34, 0.33])
    stades = rng.choice(
        ["Semis", "Croissance vegetative", "Floraison", "Fructification"],
        size=n_samples,
        p=[0.20, 0.35, 0.25, 0.20],
    )
    zones = rng.choice(
        ["Zone forestiere humide", "Hauts plateaux", "Savane humide", "Zone seche"],
        size=n_samples,
        p=[0.35, 0.25, 0.25, 0.15],
    )
    saisons = rng.choice(
        ["Saison des pluies", "Intersaison", "Saison seche"],
        size=n_samples,
        p=[0.45, 0.25, 0.30],
    )
    traitements = rng.choice(
        ["Aucun", "Biologique", "Fongicide", "Insecticide chimique"],
        size=n_samples,
        p=[0.42, 0.22, 0.20, 0.16],
    )
    maladies_obs = rng.choice(["Non", "Oui"], size=n_samples, p=[0.62, 0.38])
    mois_plantation = rng.integers(1, 13, size=n_samples)

    # Climat coherent avec la saison et la zone
    temp = np.zeros(n_samples)
    hum = np.zeros(n_samples)
    pluie = np.zeros(n_samples)

    for i in range(n_samples):
        base_t = {"Zone forestiere humide": 26.0, "Hauts plateaux": 21.5, "Savane humide": 28.5, "Zone seche": 32.5}[zones[i]]
        base_h = {"Zone forestiere humide": 80.0, "Hauts plateaux": 74.0, "Savane humide": 66.0, "Zone seche": 45.0}[zones[i]]
        base_p = {"Zone forestiere humide": 55.0, "Hauts plateaux": 45.0, "Savane humide": 35.0, "Zone seche": 15.0}[zones[i]]

        if saisons[i] == "Saison des pluies":
            base_t -= 1.5
            base_h += 10.0
            base_p += 35.0
        elif saisons[i] == "Saison seche":
            base_t += 2.5
            base_h -= 18.0
            base_p = max(0.0, base_p - 30.0)

        temp[i] = np.clip(rng.normal(base_t, 2.8), 14.0, 42.0)
        hum[i] = np.clip(rng.normal(base_h, 9.5), 20.0, 99.0)
        pluie[i] = np.clip(rng.normal(base_p, 22.0), 0.0, 180.0)

    # Calcul d'un score epidemiologique transparent + bruit aleatoire realiste
    scores = np.zeros(n_samples)
    for i in range(n_samples):
        s = 0.0
        # 1. Humidite elevee (facteur cle des champignons : mildiou, taches brunes)
        if hum[i] >= 80:
            s += 2.6
        elif hum[i] >= 68:
            s += 1.3

        # 2. Pluviometrie importante (eclaboussures de spores)
        if pluie[i] >= 70:
            s += 2.2
        elif pluie[i] >= 35:
            s += 1.0

        # 3. Plage de temperature favorable aux pathogenes foliaires (20-30 C)
        if 20.0 <= temp[i] <= 30.0:
            s += 0.9
        elif temp[i] > 35.0:
            s -= 0.4

        # 4. Antecedents de maladies sur la parcelle
        if maladies_obs[i] == "Oui":
            s += 2.5

        # 5. Sensibilite de la culture et du stade
        if cultures[i] == "Tomate":
            s += 0.9  # Tres sensible au mildiou/alternariose
        elif cultures[i] == "Mais":
            s += 0.4

        if stades[i] in ("Floraison", "Fructification"):
            s += 0.8
        elif stades[i] == "Croissance vegetative":
            s += 0.4

        if saisons[i] == "Saison des pluies":
            s += 0.8
        elif saisons[i] == "Saison seche":
            s -= 0.6

        # 6. Effet protecteur des traitements
        if traitements[i] == "Fongicide":
            s -= 1.6
        elif traitements[i] == "Biologique":
            s -= 1.0
        elif traitements[i] == "Insecticide chimique":
            s -= 0.7

        # Bruit de terrain (variete, sol, pratiques locales non mesurees)
        s += rng.normal(0.0, 0.75)
        scores[i] = s

    # Seuils donnant une repartition equilibree Faible / Moyen / Eleve
    q1, q2 = np.quantile(scores, [0.34, 0.67])
    niveaux = np.where(scores < q1, "Risque Faible", np.where(scores < q2, "Risque Moyen", "Risque Eleve"))

    df = pd.DataFrame({
        "type_culture": cultures,
        "stade_croissance": stades,
        "localisation": zones,
        "saison": saisons,
        "temperature": np.round(temp, 1),
        "humidite": np.round(hum, 1),
        "pluviometrie": np.round(pluie, 1),
        "traitement_utilise": traitements,
        "maladies_deja_observees": maladies_obs,
        "mois_plantation": mois_plantation,
        "niveau_risque": niveaux,
    })
    return df


def explain_risk_factors(row: dict) -> list[str]:
    """Explique en francais simple les principaux facteurs agronomiques d'une parcelle."""
    reasons = []
    if row["humidite"] >= 78:
        reasons.append(f"Humidite elevee ({row['humidite']} %), tres favorable aux maladies fongiques.")
    if row["pluviometrie"] >= 60:
        reasons.append(f"Forte pluviometrie ({row['pluviometrie']} mm), favorisant la propagation des spores.")
    if row["maladies_deja_observees"] == "Oui":
        reasons.append("Presence de maladies deja observees sur la parcelle (risque de recidive).")
    if row["saison"] == "Saison des pluies":
        reasons.append("Periode de saison des pluies propice au developpement des pathogenes.")
    if row["traitement_utilise"] == "Aucun":
        reasons.append("Aucun traitement preventif applique sur la parcelle.")
    elif row["traitement_utilise"] in ("Fongicide", "Biologique"):
        reasons.append(f"Protection {row['traitement_utilise'].lower()} en place, ce qui reduit le risque.")
    if row["type_culture"] == "Tomate" and row["humidite"] >= 70:
        reasons.append("La tomate est particulierement sensible au mildiou par temps humide.")
    if not reasons:
        reasons.append("Conditions climatiques et culturales globalement stables et peu favorables aux maladies.")
    return reasons[:4]


def main():
    print("=== 1. Generation et sauvegarde du dataset agro-meteorologique ===")
    df = generate_agronomic_dataset(n_samples=2400)
    csv_path = DATA_DIR / "risk_agrometeo_dataset.csv"
    df.to_csv(csv_path, index=False)
    print(f"Dataset sauvegarde : {csv_path} ({len(df)} lignes)")
    print("Repartition des classes :")
    print(df["niveau_risque"].value_counts())

    cat_cols = [
        "type_culture",
        "stade_croissance",
        "localisation",
        "saison",
        "traitement_utilise",
        "maladies_deja_observees",
    ]
    num_cols = ["temperature", "humidite", "pluviometrie", "mois_plantation"]
    X = df[cat_cols + num_cols]
    y = df["niveau_risque"]

    # Split strictement stratifie AVANT tout fit de preprocessing (regle anti-fuite)
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=RANDOM_STATE
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=RANDOM_STATE
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
            ("num", "passthrough", num_cols),
        ]
    )

    candidates = {
        "Baseline (Majoritaire)": DummyClassifier(strategy="most_frequent"),
        "Arbre de decision (max_depth=7)": DecisionTreeClassifier(
            max_depth=7, min_samples_leaf=10, random_state=RANDOM_STATE
        ),
        "Foret aleatoire (Random Forest)": RandomForestClassifier(
            n_estimators=200, max_depth=12, min_samples_leaf=4, random_state=RANDOM_STATE, n_jobs=-1
        ),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    comparison = {}
    fitted_pipes = {}

    print("\n=== 2. Comparaison des modeles (CV 5-fold + Validation) ===")
    for name, clf in candidates.items():
        pipe = Pipeline([("prep", preprocessor), ("clf", clf)])
        cv_scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="f1_macro")
        pipe.fit(X_train, y_train)
        val_pred = pipe.predict(X_val)
        val_acc = accuracy_score(y_val, val_pred)
        val_f1 = f1_score(y_val, val_pred, average="macro")
        comparison[name] = {
            "cv_f1_mean": round(float(cv_scores.mean()), 4),
            "cv_f1_std": round(float(cv_scores.std()), 4),
            "val_accuracy": round(float(val_acc), 4),
            "val_f1_macro": round(float(val_f1), 4),
        }
        fitted_pipes[name] = pipe
        print(f"{name:34s} | CV F1={cv_scores.mean():.4f}+/-{cv_scores.std():.4f} | Val Acc={val_acc:.4f} | Val F1={val_f1:.4f}")

    # Selection du meilleur modele sur validation
    best_name = max(comparison.keys(), key=lambda k: comparison[k]["val_f1_macro"])
    best_pipe = fitted_pipes[best_name]
    tree_pipe = fitted_pipes["Arbre de decision (max_depth=7)"]

    # Evaluation finale sur test independant
    y_test_pred = best_pipe.predict(X_test)
    test_acc = accuracy_score(y_test, y_test_pred)
    test_prec = precision_score(y_test, y_test_pred, average="macro", zero_division=0)
    test_rec = recall_score(y_test, y_test_pred, average="macro", zero_division=0)
    test_f1 = f1_score(y_test, y_test_pred, average="macro")
    cm = confusion_matrix(y_test, y_test_pred, labels=RISK_LABELS)
    rep = classification_report(y_test, y_test_pred, labels=RISK_LABELS, output_dict=True, zero_division=0)

    # Extraction des importances de variables et des regles lisibles de l'arbre
    feat_names = best_pipe.named_steps["prep"].get_feature_names_out()
    importances = best_pipe.named_steps["clf"].feature_importances_
    imp_df = pd.DataFrame({"feature": feat_names, "importance": importances}).sort_values("importance", ascending=False)

    tree_rules = export_text(
        tree_pipe.named_steps["clf"],
        feature_names=list(tree_pipe.named_steps["prep"].get_feature_names_out()),
        max_depth=4,
    )

    # Sauvegarde du meilleur modele et de l'arbre explicable
    joblib.dump(best_pipe, MODELS_DIR / "agriscan_risk_model.joblib")
    joblib.dump(tree_pipe, MODELS_DIR / "agriscan_risk_tree.joblib")

    # Graphiques : matrice de confusion + importance des variables
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    sns.heatmap(cm, annot=True, fmt="d", cmap="YlGn", xticklabels=RISK_LABELS, yticklabels=RISK_LABELS, ax=axes[0])
    axes[0].set_title(f"Matrice de confusion Risque ({best_name})\nTest Acc={test_acc*100:.1f}%, F1={test_f1*100:.1f}%", fontweight="bold")
    axes[0].set_xlabel("Risque predit")
    axes[0].set_ylabel("Risque reel")

    top_imp = imp_df.head(10).iloc[::-1]
    axes[1].barh(top_imp["feature"], top_imp["importance"], color="#1B5E3F")
    axes[1].set_title("Top 10 des facteurs les plus determinants", fontweight="bold")
    axes[1].set_xlabel("Importance relative")

    plt.tight_layout()
    plt.savefig(FIG_DIR / "06_risk_evaluation.png", dpi=150)
    plt.close()

    # Exemple d'explication sur 1 parcelle de test
    sample_row = X_test.iloc[0].to_dict()
    sample_pred = best_pipe.predict(X_test.iloc[[0]])[0]
    sample_reasons = explain_risk_factors(sample_row)

    metrics = {
        "best_model": best_name,
        "comparison": comparison,
        "test_accuracy": round(float(test_acc), 4),
        "test_precision_macro": round(float(test_prec), 4),
        "test_recall_macro": round(float(test_rec), 4),
        "test_f1_macro": round(float(test_f1), 4),
        "top_features": imp_df.head(10).to_dict(orient="records"),
        "per_class_report": rep,
        "sample_prediction_demo": {
            "inputs": sample_row,
            "predicted_risk": sample_pred,
            "explanations_fr": sample_reasons,
        },
        "decision_tree_rules_preview": tree_rules,
    }
    with open(PROJECT_ROOT / "reports" / "risk_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    print("\n================ RESULTATS TEST RISQUE ================")
    print(f"Meilleur modele : {best_name}")
    print(f"Accuracy test   : {test_acc*100:.2f}%")
    print(f"Precision macro : {test_prec*100:.2f}%")
    print(f"Rappel macro    : {test_rec*100:.2f}%")
    print(f"F1-score macro  : {test_f1*100:.2f}%")
    print("Exemple d'explication :", sample_pred, "->", sample_reasons)


if __name__ == "__main__":
    main()
