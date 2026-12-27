# -*- coding: utf-8 -*-
"""
train_pipeline.py — LOCAL training pipeline for the MQ-OSCC hybrid model.

Mirrors the original Google-Colab notebook (histopathological.py) but runs
entirely on a local machine with PyTorch + PennyLane (no TensorFlow needed,
because the Colab .keras file is not part of this repo).

Pipeline (same as notebook):
    image 224x224 -> CNN -> 128-d deep features -> PCA -> 4 features
    -> MinMaxScaler(0, pi) -> 4-qubit quantum circuit -> classifier
    -> OSCC probability

Artifacts written to ./models/ :
    cnn_feature_extractor.pth   - trained PyTorch CNN (state_dict)
    cnn_pca_4_components.pkl    - sklearn PCA(128 -> 4)
    quantum_feature_scaler.pkl  - sklearn MinMaxScaler(0, pi)
    hybrid_qml_best.pth         - trained hybrid quantum model (state_dict)
    dataset_manifest.csv        - image list used for training
    model_metrics.json          - test metrics for CNN and Hybrid QML
    Confusion_Matrix_CNN_vs_QML.png
    ROC_CNN_vs_QML.png
    cnn_deep_features.npz / quantum_input_features.npz

Run:  python train_pipeline.py
"""

import copy
import json
import os
import time

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pennylane as qml
import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score,
                             roc_curve)
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import DataLoader, Dataset

# ------------------------------------------------------------------
# Config
# ------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODELS_DIR, exist_ok=True)

IMG_SIZE = 224
CLASSES = ["Normal", "OSCC"]          # label 0 = Normal, 1 = OSCC
IMG_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}

CNN_EPOCHS = 30
CNN_PATIENCE = 5
CNN_LR = 1e-4
CNN_BATCH = 32

QML_EPOCHS = 20
QML_LR = 1e-3
QML_BATCH = 16
N_QUBITS = 4
N_QLAYERS = 2

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

DEVICE = torch.device("cpu")          # quantum sim is CPU-only anyway
torch.set_num_threads(max(1, os.cpu_count() - 1))


# ------------------------------------------------------------------
# 1. Build manifest from local train/val/test folders
# ------------------------------------------------------------------
def build_manifest():
    records = []
    for split in ("train", "val", "test"):
        for cls in CLASSES:
            folder = os.path.join(BASE_DIR, split, cls)
            if not os.path.isdir(folder):
                continue
            for name in sorted(os.listdir(folder)):
                if os.path.splitext(name)[1].lower() in IMG_EXTS:
                    records.append({
                        "image_path": os.path.join(folder, name),
                        "filename": name,
                        "split": split,
                        "class": cls,
                        "label": 0 if cls == "Normal" else 1,
                    })
    df = pd.DataFrame(records)
    df.to_csv(os.path.join(MODELS_DIR, "dataset_manifest.csv"), index=False)
    print("MANIFEST")
    print(df.groupby(["split", "class"]).size().unstack(fill_value=0))
    return df


# ------------------------------------------------------------------
# 2. Dataset / preprocessing (same as notebook: resize + /255)
# ------------------------------------------------------------------
class HistologyDataset(Dataset):
    def __init__(self, df):
        self.paths = df["image_path"].tolist()
        self.labels = df["label"].astype(int).tolist()

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        img = img.resize((IMG_SIZE, IMG_SIZE))
        arr = np.asarray(img, dtype=np.float32) / 255.0
        x = torch.from_numpy(arr).permute(2, 0, 1)      # HWC -> CHW
        return x, float(self.labels[idx])


# ------------------------------------------------------------------
# 3. PyTorch replica of the Keras CNN baseline (Cell 25)
# ------------------------------------------------------------------
class OSCC_CNN(nn.Module):
    """Conv32-pool / Conv64-pool / Conv128-pool / GAP / Dense128 / Dense1."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)   # Grad-CAM target
        self.pool = nn.MaxPool2d(2)
        self.fc1 = nn.Linear(128, 128)
        self.drop = nn.Dropout(0.4)
        self.fc2 = nn.Linear(128, 1)
        self.relu = nn.ReLU()

    def features(self, x):
        """128-d deep feature vector (input to PCA)."""
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        x = self.pool(self.relu(self.conv3(x)))
        x = x.mean(dim=(2, 3))                          # global avg pool
        return self.relu(self.fc1(x))

    def forward(self, x):
        return self.fc2(self.drop(self.features(x))).squeeze(-1)  # logits


# ------------------------------------------------------------------
# 4. Hybrid quantum-classical model (Cell 32 — identical)
# ------------------------------------------------------------------
dev = qml.device("default.qubit", wires=N_QUBITS)


@qml.qnode(dev, interface="torch", diff_method="backprop")
def hybrid_qnode(inputs, weights):
    qml.AngleEmbedding(inputs, wires=range(N_QUBITS), rotation="Y")
    qml.StronglyEntanglingLayers(weights, wires=range(N_QUBITS))
    return [qml.expval(qml.PauliZ(i)) for i in range(N_QUBITS)]


_quantum_layer = qml.qnn.TorchLayer(
    hybrid_qnode, {"weights": (N_QLAYERS, N_QUBITS, 3)}
)


class HybridQuantumClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.quantum = _quantum_layer
        self.classifier = nn.Sequential(
            nn.Linear(4, 16),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(16, 1),
        )

    def forward(self, x):
        return self.classifier(self.quantum(x)).squeeze(-1)


# ------------------------------------------------------------------
# Training helpers
# ------------------------------------------------------------------
def train_cnn(train_ld, val_ld):
    model = OSCC_CNN().to(DEVICE)
    crit = nn.BCEWithLogitsLoss()
    opt = optim.Adam(model.parameters(), lr=CNN_LR)
    sched = optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="min", factor=0.5, patience=2, min_lr=1e-7
    )
    best_loss, best_state, bad = float("inf"), None, 0

    for ep in range(1, CNN_EPOCHS + 1):
        model.train()
        tl = 0.0
        for x, y in train_ld:
            opt.zero_grad()
            loss = crit(model(x), y)
            loss.backward()
            opt.step()
            tl += loss.item() * len(y)
        tl /= len(train_ld.dataset)

        model.eval()
        vl = 0.0
        with torch.no_grad():
            for x, y in val_ld:
                vl += crit(model(x), y).item() * len(y)
        vl /= len(val_ld.dataset)
        sched.step(vl)

        flag = ""
        if vl < best_loss:
            best_loss, best_state, bad = vl, copy.deepcopy(model.state_dict()), 0
            flag = "  *best"
        else:
            bad += 1
        print(f"CNN epoch {ep:02d}/{CNN_EPOCHS}  train={tl:.4f}  val={vl:.4f}{flag}",
              flush=True)
        if bad >= CNN_PATIENCE:
            print("Early stopping.")
            break

    model.load_state_dict(best_state)
    return model


def extract_features(model, loader):
    model.eval()
    feats = []
    with torch.no_grad():
        for x, _ in loader:
            feats.append(model.features(x).numpy())
    return np.concatenate(feats)


def train_hybrid(Xtr, ytr, Xva, yva):
    tr_ds = torch.utils.data.TensorDataset(
        torch.tensor(Xtr, dtype=torch.float32),
        torch.tensor(ytr, dtype=torch.float32))
    va_ds = torch.utils.data.TensorDataset(
        torch.tensor(Xva, dtype=torch.float32),
        torch.tensor(yva, dtype=torch.float32))
    tr_ld = DataLoader(tr_ds, batch_size=QML_BATCH, shuffle=True)
    va_ld = DataLoader(va_ds, batch_size=QML_BATCH, shuffle=False)

    model = HybridQuantumClassifier().to(DEVICE)
    crit = nn.BCEWithLogitsLoss()
    opt = optim.Adam(model.parameters(), lr=QML_LR)

    best_loss, best_state = float("inf"), None
    for ep in range(1, QML_EPOCHS + 1):
        model.train()
        tl = 0.0
        for x, y in tr_ld:
            opt.zero_grad()
            loss = crit(model(x), y)
            loss.backward()
            opt.step()
            tl += loss.item() * len(y)
        tl /= len(tr_ds)

        model.eval()
        vl = 0.0
        with torch.no_grad():
            for x, y in va_ld:
                vl += crit(model(x), y).item() * len(y)
        vl /= len(va_ds)

        if vl < best_loss:
            best_loss, best_state = vl, copy.deepcopy(model.state_dict())
        print(f"QML epoch {ep:02d}/{QML_EPOCHS}  train={tl:.4f}  val={vl:.4f}",
              flush=True)

    model.load_state_dict(best_state)
    return model


def eval_probs_cnn(cnn, loader):
    cnn.eval()
    probs, labels = [], []
    with torch.no_grad():
        for x, y in loader:
            probs.extend(torch.sigmoid(cnn(x)).numpy().tolist())
            labels.extend(y)
    return np.array(probs), np.array(labels, dtype=int)


def eval_probs_qml(model, X, y):
    model.eval()
    Xt = torch.tensor(X, dtype=torch.float32)
    with torch.no_grad():
        probs = torch.sigmoid(model(Xt)).numpy()
    return probs, np.array(y, dtype=int)


def metrics_dict(y_true, y_prob):
    y_pred = (y_prob >= 0.5).astype(int)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------
def main():
    t0 = time.time()
    df = build_manifest()
    train_df, val_df, test_df = (df[df.split == s] for s in ("train", "val", "test"))

    train_ld = DataLoader(HistologyDataset(train_df), batch_size=CNN_BATCH,
                          shuffle=True, num_workers=0)
    val_ld = DataLoader(HistologyDataset(val_df), batch_size=CNN_BATCH,
                        shuffle=False, num_workers=0)
    test_ld = DataLoader(HistologyDataset(test_df), batch_size=CNN_BATCH,
                         shuffle=False, num_workers=0)

    # ---- CNN -------------------------------------------------------
    print("\n=== TRAIN CNN BASELINE ===")
    cnn = train_cnn(train_ld, val_ld)
    torch.save(cnn.state_dict(),
               os.path.join(MODELS_DIR, "cnn_feature_extractor.pth"))

    # ---- deep features ---------------------------------------------
    print("\n=== EXTRACT 128-d FEATURES ===")
    F_train = extract_features(cnn, train_ld)
    F_val = extract_features(cnn, val_ld)
    F_test = extract_features(cnn, test_ld)
    y_train = train_df["label"].to_numpy()
    y_val = val_df["label"].to_numpy()
    y_test = test_df["label"].to_numpy()
    np.savez_compressed(os.path.join(MODELS_DIR, "cnn_deep_features.npz"),
                        F_train=F_train, F_val=F_val, F_test=F_test,
                        y_train=y_train, y_val=y_val, y_test=y_test)

    # ---- PCA + quantum scaling -------------------------------------
    print("\n=== PCA(128->4) + MinMaxScaler(0,pi) ===")
    pca = PCA(n_components=4, random_state=SEED)
    Fp_train = pca.fit_transform(F_train)
    Fp_val = pca.transform(F_val)
    Fp_test = pca.transform(F_test)
    scaler = MinMaxScaler(feature_range=(0, np.pi))
    Q_train = scaler.fit_transform(Fp_train)
    Q_val = scaler.transform(Fp_val)
    Q_test = scaler.transform(Fp_test)
    print("PCA explained variance:", pca.explained_variance_ratio_.round(4),
          "| total:", round(float(pca.explained_variance_ratio_.sum()) * 100, 2), "%")

    joblib.dump(pca, os.path.join(MODELS_DIR, "cnn_pca_4_components.pkl"))
    joblib.dump(scaler, os.path.join(MODELS_DIR, "quantum_feature_scaler.pkl"))
    np.savez_compressed(os.path.join(MODELS_DIR, "quantum_input_features.npz"),
                        Q_train=Q_train, Q_val=Q_val, Q_test=Q_test,
                        y_train=y_train, y_val=y_val, y_test=y_test)

    # ---- hybrid quantum model --------------------------------------
    print("\n=== TRAIN HYBRID QML ===")
    hybrid = train_hybrid(Q_train, y_train, Q_val, y_val)
    torch.save(hybrid.state_dict(),
               os.path.join(MODELS_DIR, "hybrid_qml_best.pth"))

    # ---- evaluation -------------------------------------------------
    print("\n=== TEST EVALUATION ===")
    p_cnn, y_true = eval_probs_cnn(cnn, test_ld)
    p_qml, _ = eval_probs_qml(hybrid, Q_test, y_test)

    m_cnn = metrics_dict(y_true, p_cnn)
    m_qml = metrics_dict(y_true, p_qml)
    print("CNN :", {k: round(v, 4) for k, v in m_cnn.items()
                    if k != "confusion_matrix"})
    print("QML :", {k: round(v, 4) for k, v in m_qml.items()
                    if k != "confusion_matrix"})

    with open(os.path.join(MODELS_DIR, "model_metrics.json"), "w") as f:
        json.dump({"cnn": m_cnn, "hybrid_qml": m_qml,
                   "test_probs": {"cnn": p_cnn.tolist(),
                                  "qml": p_qml.tolist(),
                                  "y_true": y_true.tolist()},
                   "pca_explained_variance":
                       pca.explained_variance_ratio_.tolist(),
                   "n_qubits": N_QUBITS, "n_layers": N_QLAYERS}, f, indent=2)

    # ---- plots ------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, m, title in zip(axes, (m_cnn, m_qml),
                            ("Classical CNN", "Hybrid QML")):
        cm = np.array(m["confusion_matrix"])
        im = ax.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                        fontsize=14, fontweight="bold")
        ax.set_xticks([0, 1], CLASSES); ax.set_yticks([0, 1], CLASSES)
        ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(title)
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.suptitle("Test Confusion Matrices")
    fig.tight_layout()
    fig.savefig(os.path.join(MODELS_DIR, "Confusion_Matrix_CNN_vs_QML.png"),
                dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 5))
    for p, name in ((p_cnn, "CNN"), (p_qml, "Hybrid QML")):
        fpr, tpr, _ = roc_curve(y_true, p)
        ax.plot(fpr, tpr, label=f"{name} (AUC={roc_auc_score(y_true, p):.3f})")
    ax.plot([0, 1], [0, 1], "--", color="grey")
    ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves — Test Set"); ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(MODELS_DIR, "ROC_CNN_vs_QML.png"), dpi=160)
    plt.close(fig)

    print(f"\nDONE in {(time.time() - t0) / 60:.1f} min — artifacts in ./models/")


if __name__ == "__main__":
    main()
