"""Service d'inference Vision (Module 1) + Base de connaissances (Module 2)."""

import io
import json
import time
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, UnidentifiedImageError
from torchvision import models, transforms

from backend.config import (
    AGRONOMIC_DISCLAIMER,
    CONFIDENCE_THRESHOLD,
    KNOWLEDGE_BASE_PATH,
    VISION_MODEL_PATH,
)


class VisionService:
    def __init__(self) -> None:
        self.device = torch.device("cpu")
        self.model: Optional[nn.Module] = None
        self.class_names: list[str] = []
        self.transform = None
        self.knowledge_base: dict = {}
        self._load_knowledge_base()
        self._load_model()

    def _load_knowledge_base(self) -> None:
        with open(KNOWLEDGE_BASE_PATH, "r", encoding="utf-8") as f:
            self.knowledge_base = json.load(f)

    def _load_model(self) -> None:
        ckpt = torch.load(VISION_MODEL_PATH, map_location=self.device, weights_only=False)
        self.class_names = ckpt["class_names"]
        img_size = ckpt.get("img_size", 224)
        mean = ckpt.get("mean", [0.485, 0.456, 0.406])
        std = ckpt.get("std", [0.229, 0.224, 0.225])

        model = models.mobilenet_v3_small(weights=None)
        in_features = model.classifier[3].in_features
        model.classifier[3] = nn.Linear(in_features, len(self.class_names))
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        self.model = model

        self.transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])

    def get_card(self, class_key: str) -> dict:
        raw = self.knowledge_base["classes"][class_key]
        return {
            "class_key": class_key,
            **raw,
            "avertissement": self.knowledge_base.get("avertissement_general", AGRONOMIC_DISCLAIMER),
        }

    def list_cards(self, culture: Optional[str] = None) -> list[dict]:
        cards = [self.get_card(k) for k in sorted(self.knowledge_base["classes"].keys())]
        if culture:
            norm = culture.strip().lower().replace("ï", "i")
            cards = [c for c in cards if c["culture"].lower().replace("ï", "i") == norm]
        return cards

    @staticmethod
    def _check_image_quality(im: Image.Image) -> Optional[str]:
        w, h = im.size
        if w < 64 or h < 64:
            return "La photo est trop petite. Rapprochez-vous de la feuille et reprenez la photo."
        gray = np.asarray(im.convert("L"), dtype=np.float32)
        if gray.std() < 10.0:
            return "La photo manque de contraste ou est trop uniforme. Essayez dans un endroit mieux eclaire."
        return None

    def predict(self, image_bytes: bytes) -> dict:
        t0 = time.perf_counter()
        try:
            im = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        except (UnidentifiedImageError, OSError) as exc:
            raise ValueError("Fichier image invalide ou corrompu.") from exc

        quality_warning = self._check_image_quality(im)
        tensor = self.transform(im).unsqueeze(0)

        with torch.no_grad():
            logits = self.model(tensor)
            probs = torch.softmax(logits, dim=1)[0].cpu().numpy()

        top_indices = np.argsort(probs)[::-1][:3]
        best_idx = int(top_indices[0])
        best_key = self.class_names[best_idx]
        best_conf = float(probs[best_idx])

        card = self.get_card(best_key)
        uncertain = (best_conf < CONFIDENCE_THRESHOLD) or (quality_warning is not None)

        if quality_warning:
            conf_msg = quality_warning
        elif best_conf < CONFIDENCE_THRESHOLD:
            conf_msg = (
                f"Resultat incertain (confiance de {best_conf * 100:.0f} %). "
                "Reprenez une photo nette de la feuille en plein jour pour confirmer."
            )
        elif best_conf < 0.80:
            conf_msg = f"Diagnostic probable (confiance de {best_conf * 100:.0f} %)."
        else:
            conf_msg = f"Diagnostic fiable (confiance de {best_conf * 100:.0f} %)."

        top_predictions = []
        for idx in top_indices:
            k = self.class_names[int(idx)]
            c = self.knowledge_base["classes"][k]
            top_predictions.append({
                "class_key": k,
                "nom_fr": c["nom_fr"],
                "culture": c["culture"],
                "probabilite": round(float(probs[int(idx)]), 4),
            })

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "culture": card["culture"],
            "class_key": best_key,
            "nom_fr": card["nom_fr"],
            "est_saine": card["est_saine"],
            "confiance": round(best_conf, 4),
            "incertain": uncertain,
            "message_confiance": conf_msg,
            "top_predictions": top_predictions,
            "fiche_agronomique": card,
            "avertissement": AGRONOMIC_DISCLAIMER,
            "latence_ms": latency_ms,
        }
