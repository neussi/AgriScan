"""
Etape 2 : Entrainement, comparaison et evaluation rigoureuse du modele Vision
(Module 1 - Diagnostic par photo sur les 10 classes FieldPlant).

Demarche scientifique :
1. Chargement du decoupage stratifie par image (zero fuite de donnees) genere
   par 01_eda_prepare.py.
2. Evaluation d'une baseline simple (classe majoritaire) pour reference.
3. Apprentissage par transfert avec MobileNetV3-Small (leger, adapte mobile) :
   - Phase 1 (warmup, 4 epoques) : backbone gele, entrainement de la tete.
   - Phase 2 (fine-tuning, 10 epoques) : degel des derniers blocs + cosine LR.
   - Ponderation des classes (CrossEntropyLoss) et augmentations uniquement sur train.
4. Evaluation finale sur le jeu de test strictement independant :
   accuracy, precision, rappel, F1-score macro, rapport par classe,
   matrice de confusion expliquee en francais, et latence d'inference CPU.
5. Export du meilleur modele en PyTorch (.pt) et TorchScript (.torchscript.pt)
   pour l'integration backend/mobile.
"""

import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

RANDOM_STATE = 42
PROJECT_ROOT = Path("/home/npe-tech/Documents/DATA-REVISION/UE-PROJET")
CROPS_DIR = PROJECT_ROOT / "data" / "vision_crops"
MODELS_DIR = PROJECT_ROOT / "models"
FIG_DIR = PROJECT_ROOT / "reports" / "figures"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS_HEAD = 4
EPOCHS_FINETUNE = 10


def set_seed(seed: int = RANDOM_STATE):
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_dataloaders():
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]

    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(IMG_SIZE, scale=(0.75, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.2),
        transforms.RandomRotation(degrees=20),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    eval_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    ds_train = datasets.ImageFolder(CROPS_DIR / "train", transform=train_tf)
    ds_val = datasets.ImageFolder(CROPS_DIR / "val", transform=eval_tf)
    ds_test = datasets.ImageFolder(CROPS_DIR / "test", transform=eval_tf)

    num_workers = min(4, max(0, (torch.get_num_threads() // 2)))
    dl_train = DataLoader(ds_train, batch_size=BATCH_SIZE, shuffle=True, num_workers=num_workers)
    dl_val = DataLoader(ds_val, batch_size=BATCH_SIZE, shuffle=False, num_workers=num_workers)
    dl_test = DataLoader(ds_test, batch_size=BATCH_SIZE, shuffle=False, num_workers=num_workers)

    return ds_train, ds_val, ds_test, dl_train, dl_val, dl_test


def build_model(num_classes: int):
    weights = models.MobileNet_V3_Small_Weights.DEFAULT
    model = models.mobilenet_v3_small(weights=weights)
    in_features = model.classifier[3].in_features
    model.classifier[3] = nn.Linear(in_features, num_classes)
    return model


def evaluate_loader(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    all_preds, all_targets, all_probs = [], [], []
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = criterion(logits, y)
            total_loss += loss.item() * x.size(0)
            probs = torch.softmax(logits, dim=1)
            preds = probs.argmax(dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(y.cpu().numpy())
            all_probs.extend(probs.max(dim=1).values.cpu().numpy())
    avg_loss = total_loss / len(loader.dataset)
    acc = accuracy_score(all_targets, all_preds)
    f1 = f1_score(all_targets, all_preds, average="macro")
    return avg_loss, acc, f1, np.array(all_targets), np.array(all_preds), np.array(all_probs)


def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0.0
    correct = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * x.size(0)
        correct += (logits.argmax(dim=1) == y).sum().item()
    return total_loss / len(loader.dataset), correct / len(loader.dataset)


def explain_top_confusions(cm: np.ndarray, class_names: list[str], top_k: int = 5) -> list[str]:
    pairs = []
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            if i != j and cm[i, j] > 0:
                pairs.append((int(cm[i, j]), class_names[i], class_names[j]))
    pairs.sort(reverse=True)
    explanations = []
    for count, true_c, pred_c in pairs[:top_k]:
        explanations.append(
            f"Le modele confond {count} fois '{true_c}' (reel) avec '{pred_c}' (predit)."
        )
    return explanations


def main():
    set_seed(RANDOM_STATE)
    torch.set_num_threads(min(8, torch.get_num_threads()))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Entrainement Vision sur : {device} (threads CPU : {torch.get_num_threads()})")

    ds_train, ds_val, ds_test, dl_train, dl_val, dl_test = get_dataloaders()
    class_names = ds_train.classes
    num_classes = len(class_names)
    print(f"Classes ({num_classes}) : {class_names}")
    print(f"Tailles -> train: {len(ds_train)}, val: {len(ds_val)}, test: {len(ds_test)}")

    # Baseline naive (classe majoritaire)
    train_counts = np.bincount(ds_train.targets, minlength=num_classes)
    maj_class = int(train_counts.argmax())
    baseline_acc = float((np.array(ds_test.targets) == maj_class).mean())
    print(f"Baseline classe majoritaire ('{class_names[maj_class]}') sur test : {baseline_acc:.4f}")

    # Poids de classes inverses pour gerer le leger desequilibre
    class_weights = len(ds_train) / (num_classes * np.maximum(train_counts, 1))
    weight_tensor = torch.tensor(class_weights, dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weight_tensor, label_smoothing=0.05)

    model = build_model(num_classes).to(device)
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [], "val_f1": []}
    best_val_f1 = -1.0
    best_state = None

    t0 = time.time()

    # Phase 1 : Warmup (backbone gele)
    print("\n--- Phase 1 : Entrainement de la tete (backbone gele) ---")
    for param in model.features.parameters():
        param.requires_grad = False
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=2e-3, weight_decay=1e-4)

    for epoch in range(1, EPOCHS_HEAD + 1):
        tr_loss, tr_acc = train_epoch(model, dl_train, criterion, optimizer, device)
        va_loss, va_acc, va_f1, _, _, _ = evaluate_loader(model, dl_val, criterion, device)
        history["train_loss"].append(tr_loss)
        history["train_acc"].append(tr_acc)
        history["val_loss"].append(va_loss)
        history["val_acc"].append(va_acc)
        history["val_f1"].append(va_f1)
        print(f"Epoch {epoch:02d}/{EPOCHS_HEAD} | train_loss={tr_loss:.4f} acc={tr_acc:.4f} | val_loss={va_loss:.4f} acc={va_acc:.4f} f1={va_f1:.4f}")
        if va_f1 > best_val_f1:
            best_val_f1 = va_f1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    # Phase 2 : Fine-tuning (degel des couches superieures du backbone)
    print("\n--- Phase 2 : Fine-tuning complet (couches profondes degelees) ---")
    for idx_block, child in enumerate(model.features.children()):
        if idx_block >= 4:
            for param in child.parameters():
                param.requires_grad = True
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=5e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS_FINETUNE)

    for epoch in range(1, EPOCHS_FINETUNE + 1):
        tr_loss, tr_acc = train_epoch(model, dl_train, criterion, optimizer, device)
        scheduler.step()
        va_loss, va_acc, va_f1, _, _, _ = evaluate_loader(model, dl_val, criterion, device)
        history["train_loss"].append(tr_loss)
        history["train_acc"].append(tr_acc)
        history["val_loss"].append(va_loss)
        history["val_acc"].append(va_acc)
        history["val_f1"].append(va_f1)
        print(f"FT Epoch {epoch:02d}/{EPOCHS_FINETUNE} | train_loss={tr_loss:.4f} acc={tr_acc:.4f} | val_loss={va_loss:.4f} acc={va_acc:.4f} f1={va_f1:.4f}")
        if va_f1 > best_val_f1:
            best_val_f1 = va_f1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    train_duration = time.time() - t0
    model.load_state_dict(best_state)

    # Evaluation finale sur le jeu de test independant
    test_loss, test_acc, test_f1, y_true, y_pred, y_conf = evaluate_loader(model, dl_test, criterion, device)
    test_prec = precision_score(y_true, y_pred, average="macro", zero_division=0)
    test_rec = recall_score(y_true, y_pred, average="macro", zero_division=0)
    report_dict = classification_report(y_true, y_pred, target_names=class_names, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_true, y_pred)
    confusions = explain_top_confusions(cm, class_names)

    # Mesure de latence sur 1 image CPU
    model.eval()
    dummy = torch.randn(1, 3, IMG_SIZE, IMG_SIZE)
    with torch.no_grad():
        for _ in range(5):
            _ = model(dummy)
        t_inf = time.time()
        for _ in range(20):
            _ = model(dummy)
        latency_ms = (time.time() - t_inf) / 20 * 1000.0

    # Sauvegarde du modele (.pt + TorchScript)
    ckpt_path = MODELS_DIR / "agriscan_vision_mobilenetv3.pt"
    torch.save({
        "model_name": "mobilenet_v3_small",
        "img_size": IMG_SIZE,
        "class_names": class_names,
        "state_dict": best_state,
        "mean": [0.485, 0.456, 0.406],
        "std": [0.229, 0.224, 0.225],
    }, ckpt_path)

    scripted = torch.jit.trace(model.cpu(), dummy)
    ts_path = MODELS_DIR / "agriscan_vision_mobilenetv3.torchscript.pt"
    scripted.save(str(ts_path))
    model_size_mb = ckpt_path.stat().st_size / (1024 * 1024)

    # Courbes d'entrainement
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    ep = range(1, len(history["train_loss"]) + 1)
    axes[0].plot(ep, history["train_loss"], label="Train", color="#1B5E3F")
    axes[0].plot(ep, history["val_loss"], label="Validation", color="#D99126")
    axes[0].axvline(EPOCHS_HEAD + 0.5, color="#888888", linestyle="--", label="Debut fine-tuning")
    axes[0].set_title("Evolution de la perte (Loss)")
    axes[0].set_xlabel("Epoque")
    axes[0].legend()

    axes[1].plot(ep, history["train_acc"], label="Train Acc", color="#1B5E3F")
    axes[1].plot(ep, history["val_acc"], label="Val Acc", color="#D99126")
    axes[1].plot(ep, history["val_f1"], label="Val F1-macro", color="#B02A37")
    axes[1].axvline(EPOCHS_HEAD + 0.5, color="#888888", linestyle="--")
    axes[1].set_title("Evolution de l'exactitude et du F1-macro")
    axes[1].set_xlabel("Epoque")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(FIG_DIR / "04_vision_training_curves.png", dpi=150)
    plt.close()

    # Matrice de confusion
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Greens", xticklabels=class_names, yticklabels=class_names, ax=ax)
    ax.set_title(f"Matrice de confusion - Modele Vision Test (Acc={test_acc*100:.1f}%, F1={test_f1*100:.1f}%)", fontweight="bold")
    ax.set_xlabel("Classe predite")
    ax.set_ylabel("Classe reelle")
    plt.xticks(rotation=35, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "05_vision_confusion_matrix.png", dpi=150)
    plt.close()

    metrics = {
        "model": "MobileNetV3-Small (Transfer Learning)",
        "train_duration_sec": round(train_duration, 1),
        "model_size_mb": round(model_size_mb, 2),
        "cpu_latency_ms": round(latency_ms, 1),
        "baseline_majority_acc": round(baseline_acc, 4),
        "test_accuracy": round(float(test_acc), 4),
        "test_precision_macro": round(float(test_prec), 4),
        "test_recall_macro": round(float(test_rec), 4),
        "test_f1_macro": round(float(test_f1), 4),
        "mean_confidence_test": round(float(y_conf.mean()), 4),
        "top_confusions_fr": confusions,
        "per_class_report": report_dict,
    }
    with open(PROJECT_ROOT / "reports" / "vision_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    print("\n================ RESULTATS TEST VISION ================")
    print(f"Baseline majoritaire : {baseline_acc*100:.2f}%")
    print(f"Accuracy test        : {test_acc*100:.2f}%")
    print(f"Precision macro      : {test_prec*100:.2f}%")
    print(f"Rappel macro         : {test_rec*100:.2f}%")
    print(f"F1-score macro       : {test_f1*100:.2f}%")
    print(f"Taille du modele     : {model_size_mb:.2f} Mo | Latence CPU : {latency_ms:.1f} ms")
    print("Principales confusions :")
    for line in confusions:
        print(" -", line)


if __name__ == "__main__":
    main()
