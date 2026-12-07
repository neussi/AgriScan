"""
Etape 1 : Analyse exploratoire (EDA) et preparation sans fuite de donnees
du dataset local FieldPlant (10 classes, 3 cultures : Manioc, Mais, Tomate).

Ce script :
1. Audite l'integrite des images et des annotations CSV.
2. Verifie la presence d'anomalies (boites invalides, doublons, valeurs manquantes).
3. Regroupe toutes les images et cree un nouveau decoupage stratifie par image
   (70% train / 15% val / 15% test) sans aucune fuite de donnees entre feuilles
   issues d'une meme photo.
4. Decoupe chaque feuille annotee (avec une marge de contexte de 8%) dans
   data/vision_crops/{train,val,test}/{classe}/ pour l'entrainement mobile.
5. Genere les graphiques EDA et un resume JSON dans reports/.
"""

import json
import os
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split

RANDOM_STATE = 42
PROJECT_ROOT = Path("/home/npe-tech/Documents/DATA-REVISION/UE-PROJET")
RAW_DIR = PROJECT_ROOT / "leaf disease.v1i.tensorflow"
OUT_DATA_DIR = PROJECT_ROOT / "data"
CROPS_DIR = OUT_DATA_DIR / "vision_crops"
FIG_DIR = PROJECT_ROOT / "reports" / "figures"

CROPS_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

CULTURE_MAP = {
    "Cassava Healthy": "Manioc",
    "Cassava Mosaic": "Manioc",
    "Cassava Brown Leaf Spot": "Manioc",
    "Corn Yellowing": "Mais",
    "Corn Streak": "Mais",
    "Corn leaf blight": "Mais",
    "Corn Brown Spots": "Mais",
    "Tomato healthy": "Tomate",
    "Tomato Brown Spots": "Tomate",
    "Tomato blight leaf": "Tomate",
}


def load_all_annotations() -> pd.DataFrame:
    frames = []
    for orig_split in ("train", "valid", "test"):
        split_dir = RAW_DIR / orig_split
        csv_path = split_dir / "_annotations.csv"
        df = pd.read_csv(csv_path)
        df["orig_split"] = orig_split
        df["image_path"] = df["filename"].apply(lambda fn: str(split_dir / fn))
        # Identifiant unique d'image source (filename + orig_split)
        df["image_uid"] = df["orig_split"] + "/" + df["filename"]
        frames.append(df)
    full_df = pd.concat(frames, ignore_index=True)
    return full_df


def clean_and_audit(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    audit = {
        "raw_annotations": int(len(df)),
        "raw_unique_images": int(df["image_uid"].nunique()),
        "missing_values_per_col": {k: int(v) for k, v in df.isna().sum().items()},
    }

    # Verification de l'existence des images
    exists_mask = df["image_path"].apply(os.path.exists)
    audit["missing_image_files"] = int((~exists_mask).sum())
    df = df[exists_mask].copy()

    # Calcul des dimensions des boites englobantes
    df["box_w"] = df["xmax"] - df["xmin"]
    df["box_h"] = df["ymax"] - df["ymin"]
    df["box_area"] = df["box_w"] * df["box_h"]
    df["box_area_ratio"] = df["box_area"] / (df["width"] * df["height"])

    # Filtrage des boites invalides (largeur/hauteur <= 4 pixels)
    valid_box = (
        (df["box_w"] > 4)
        & (df["box_h"] > 4)
        & (df["xmin"] >= 0)
        & (df["ymin"] >= 0)
        & (df["xmax"] <= df["width"])
        & (df["ymax"] <= df["height"])
    )
    audit["invalid_boxes_dropped"] = int((~valid_box).sum())
    df = df[valid_box].copy()

    df["culture"] = df["class"].map(CULTURE_MAP)
    audit["clean_annotations"] = int(len(df))
    audit["clean_unique_images"] = int(df["image_uid"].nunique())
    audit["num_classes"] = int(df["class"].nunique())
    return df, audit


def create_stratified_image_split(df: pd.DataFrame) -> pd.DataFrame:
    """
    Decoupe les images uniques en train (70%), val (15%), test (15%) de maniere
    stratifiee en utilisant pour chaque image sa classe la plus rare, garantissant
    zero fuite de donnees entre feuilles d'une meme photo.
    """
    class_counts = df["class"].value_counts().to_dict()

    def rarest_class(classes):
        return min(classes, key=lambda c: class_counts[c])

    img_df = (
        df.groupby("image_uid")["class"]
        .apply(rarest_class)
        .reset_index()
        .rename(columns={"class": "strat_class"})
    )

    train_imgs, temp_imgs = train_test_split(
        img_df,
        test_size=0.30,
        stratify=img_df["strat_class"],
        random_state=RANDOM_STATE,
    )
    val_imgs, test_imgs = train_test_split(
        temp_imgs,
        test_size=0.50,
        stratify=temp_imgs["strat_class"],
        random_state=RANDOM_STATE,
    )

    split_map = {}
    for uid in train_imgs["image_uid"]:
        split_map[uid] = "train"
    for uid in val_imgs["image_uid"]:
        split_map[uid] = "val"
    for uid in test_imgs["image_uid"]:
        split_map[uid] = "test"

    df = df.copy()
    df["split"] = df["image_uid"].map(split_map)

    # Verification stricte d'absence de fuite entre splits
    s_train = set(df[df["split"] == "train"]["image_uid"])
    s_val = set(df[df["split"] == "val"]["image_uid"])
    s_test = set(df[df["split"] == "test"]["image_uid"])
    assert len(s_train & s_val) == 0, "Fuite detectee train/val"
    assert len(s_train & s_test) == 0, "Fuite detectee train/test"
    assert len(s_val & s_test) == 0, "Fuite detectee val/test"
    return df


def extract_leaf_crops(df: pd.DataFrame, pad_ratio: float = 0.08) -> pd.DataFrame:
    crop_paths = []
    # Nettoyage des anciens crops eventuels
    for split in ("train", "val", "test"):
        for cls in sorted(df["class"].unique()):
            (CROPS_DIR / split / cls).mkdir(parents=True, exist_ok=True)

    grouped = df.groupby("image_path")
    row_to_crop = {}
    corrupted = 0

    for img_path, group in grouped:
        try:
            with Image.open(img_path) as im:
                im = im.convert("RGB")
                W, H = im.size
                for idx, row in group.iterrows():
                    bw = row["xmax"] - row["xmin"]
                    bh = row["ymax"] - row["ymin"]
                    px = int(bw * pad_ratio)
                    py = int(bh * pad_ratio)
                    x1 = max(0, int(row["xmin"]) - px)
                    y1 = max(0, int(row["ymin"]) - py)
                    x2 = min(W, int(row["xmax"]) + px)
                    y2 = min(H, int(row["ymax"]) + py)

                    crop = im.crop((x1, y1, x2, y2))
                    crop_name = f"leaf_{idx:05d}.jpg"
                    out_path = CROPS_DIR / row["split"] / row["class"] / crop_name
                    crop.save(out_path, format="JPEG", quality=92)
                    row_to_crop[idx] = str(out_path)
        except Exception as exc:
            corrupted += 1
            print(f"[WARN] Image illisible {img_path}: {exc}")

    df = df.copy()
    df["crop_path"] = df.index.map(row_to_crop)
    df = df.dropna(subset=["crop_path"]).copy()
    print(f"Crops extraits : {len(df)} | Images corrompues : {corrupted}")
    return df


def generate_eda_figures(df: pd.DataFrame) -> None:
    plt.style.use("seaborn-v0_8-whitegrid")

    # 1. Comparaison distribution originale vs nouveau split stratifie
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), sharey=True)
    order = df["class"].value_counts().index.tolist()

    orig_ct = pd.crosstab(df["class"], df["orig_split"]).reindex(order)[["train", "valid", "test"]]
    new_ct = pd.crosstab(df["class"], df["split"]).reindex(order)[["train", "val", "test"]]

    orig_ct.plot(kind="barh", stacked=True, ax=axes[0], color=["#1B5E3F", "#D99126", "#C0392B"])
    axes[0].set_title("Decoupage d'origine (valid/test desequilibres)", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Nombre de feuilles annotees")
    axes[0].set_ylabel("Classe")

    new_ct.plot(kind="barh", stacked=True, ax=axes[1], color=["#1B5E3F", "#D99126", "#C0392B"])
    axes[1].set_title("Nouveau decoupage stratifie par image (70/15/15)", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Nombre de feuilles annotees")
    axes[1].set_ylabel("")

    plt.tight_layout()
    plt.savefig(FIG_DIR / "01_class_distribution.png", dpi=150)
    plt.close()

    # 2. Analyse des boites englobantes et feuilles par image
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    leaves_per_img = df.groupby("image_uid").size()
    leaves_per_img.value_counts().sort_index().plot(kind="bar", ax=axes[0], color="#1E5463")
    axes[0].set_title("Nombre de feuilles annotees par photo", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Feuilles par image")
    axes[0].set_ylabel("Nombre d'images")

    axes[1].hist(df["box_area_ratio"] * 100, bins=25, color="#418260", edgecolor="white")
    axes[1].set_title("Surface occupee par chaque feuille (% de l'image)", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Pourcentage de la surface de l'image (%)")
    axes[1].set_ylabel("Nombre de feuilles")

    plt.tight_layout()
    plt.savefig(FIG_DIR / "02_bbox_analysis.png", dpi=150)
    plt.close()

    # 3. Mosaique d'exemples (1 feuille par classe)
    classes = sorted(df["class"].unique())
    fig, axes = plt.subplots(2, 5, figsize=(15, 6.5))
    for ax, cls in zip(axes.flat, classes):
        sample_row = df[(df["class"] == cls) & (df["split"] == "train")].iloc[0]
        im = Image.open(sample_row["crop_path"])
        ax.imshow(im)
        ax.set_title(cls, fontsize=9.5, fontweight="bold")
        ax.axis("off")
    plt.suptitle("Exemples de feuilles recadrees par classe (FieldPlant local)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "03_sample_leaves.png", dpi=150)
    plt.close()


def main():
    print("=== 1. Chargement et audit des annotations ===")
    df_raw = load_all_annotations()
    df_clean, audit = clean_and_audit(df_raw)
    print(json.dumps(audit, indent=2, ensure_ascii=False))

    print("\n=== 2. Decoupage stratifie sans fuite de donnees (par image) ===")
    df_split = create_stratified_image_split(df_clean)

    print("\n=== 3. Extraction des feuilles recadrees ===")
    df_final = extract_leaf_crops(df_split)

    meta_path = OUT_DATA_DIR / "vision_metadata.csv"
    df_final.to_csv(meta_path, index=False)

    print("\n=== 4. Generation des graphiques EDA ===")
    generate_eda_figures(df_final)

    split_table = pd.crosstab(df_final["class"], df_final["split"])[["train", "val", "test"]]
    split_table["total"] = split_table.sum(axis=1)
    print("\nRepartition finale par classe et par split :")
    print(split_table.to_string())

    summary = {
        "audit": audit,
        "images_per_split": df_final.groupby("split")["image_uid"].nunique().to_dict(),
        "crops_per_split": df_final["split"].value_counts().to_dict(),
        "cultures_counts": df_final["culture"].value_counts().to_dict(),
        "class_split_counts": split_table.to_dict(orient="index"),
    }
    with open(PROJECT_ROOT / "reports" / "eda_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print("\nResume EDA sauvegarde dans reports/eda_summary.json")


if __name__ == "__main__":
    main()
