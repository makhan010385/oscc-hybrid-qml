# -*- coding: utf-8 -*-
"""
model_defs.py — shared model definitions + inference helpers.

Used by app.py (Streamlit). The architectures mirror the original notebook:
    CNN (PyTorch replica of the Keras baseline) -> PCA -> MinMaxScaler
    -> 4-qubit PennyLane circuit -> small dense classifier.

State-dict key names match train_pipeline.py exactly.
"""

import os

import numpy as np
import pennylane as qml
import torch
import torch.nn as nn
from PIL import Image

IMG_SIZE = 224
CLASSES = ["Normal", "OSCC"]
N_QUBITS = 4
N_QLAYERS = 2


# ------------------------------------------------------------------
# Classical CNN (feature extractor + binary head)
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
# Hybrid quantum-classical model (identical to notebook Cell 32)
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
# Inference helpers
# ------------------------------------------------------------------
def preprocess_image(pil_img):
    """PIL image -> (1,3,224,224) float tensor, same as notebook Cell 24."""
    img = pil_img.convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)


def predict_pipeline(cnn, pca, scaler, hybrid, pil_img):
    """
    Full inference pipeline.
    Returns dict with cnn_prob, qml_prob, quantum inputs/outputs, features.
    """
    x = preprocess_image(pil_img)

    with torch.no_grad():
        f = cnn.features(x).numpy()                     # (1, 128)
        cnn_prob = float(torch.sigmoid(cnn(x)).item())  # standalone CNN

    f_pca = pca.transform(f)                            # (1, 4)
    q_in = scaler.transform(f_pca).astype(np.float32)   # (1, 4) in [0, pi]

    qt = torch.tensor(q_in, dtype=torch.float32)
    with torch.no_grad():
        q_out = hybrid.quantum(qt).numpy().ravel()      # 4 PauliZ expectations
        qml_prob = float(torch.sigmoid(hybrid(qt)).item())

    return {
        "cnn_prob": cnn_prob,
        "qml_prob": qml_prob,
        "features_128": f.ravel(),
        "pca_4": f_pca.ravel(),
        "quantum_inputs": q_in.ravel(),
        "quantum_outputs": q_out,
    }


def mc_dropout_probs(hybrid, q_in, n_passes=30):
    """Monte-Carlo dropout uncertainty on the hybrid head (notebook Cell 44)."""
    hybrid.eval()
    for m in hybrid.modules():
        if isinstance(m, nn.Dropout):
            m.train()
    qt = torch.tensor(q_in, dtype=torch.float32)
    probs = []
    with torch.no_grad():
        for _ in range(n_passes):
            probs.append(float(torch.sigmoid(hybrid(qt)).item()))
    hybrid.eval()
    return np.array(probs)


def gradcam_overlay(cnn, pil_img):
    """
    Grad-CAM on conv3 (equivalent to 'conv2d_2' in the Keras notebook).
    Returns (heatmap_224x224 float [0,1], overlay_rgb uint8).
    """
    import matplotlib
    cmap = matplotlib.colormaps["jet"]

    x = preprocess_image(pil_img)
    acts, grads = {}, {}

    def fwd_hook(_m, _i, o):
        acts["a"] = o

    def bwd_hook(_m, _gi, go):
        grads["g"] = go[0]

    h1 = cnn.conv3.register_forward_hook(fwd_hook)
    h2 = cnn.conv3.register_full_backward_hook(bwd_hook)

    cnn.zero_grad()
    logit = cnn(x)
    logit.backward()
    h1.remove()
    h2.remove()

    a = acts["a"].detach()[0]                           # (128, h, w)
    g = grads["g"].detach()[0]                          # (128, h, w)
    w = g.mean(dim=(1, 2))                              # channel weights
    cam = torch.relu((a * w[:, None, None]).sum(dim=0)).numpy()
    cam = cam / (cam.max() + 1e-8)

    heat_pil = Image.fromarray(np.uint8(255 * cam)).resize(
        (IMG_SIZE, IMG_SIZE), Image.BILINEAR
    )
    heat = np.asarray(heat_pil, dtype=np.float32) / 255.0

    orig = np.asarray(
        pil_img.convert("RGB").resize((IMG_SIZE, IMG_SIZE)), dtype=np.uint8
    )
    heat_rgb = np.uint8(255 * cmap(heat)[..., :3])
    overlay = np.uint8(0.6 * orig + 0.4 * heat_rgb)
    return heat, overlay


def load_artifacts(models_dir):
    """Load CNN + PCA + scaler + hybrid model. Returns None if missing."""
    cnn_p = os.path.join(models_dir, "cnn_feature_extractor.pth")
    qml_p = os.path.join(models_dir, "hybrid_qml_best.pth")
    pca_p = os.path.join(models_dir, "cnn_pca_4_components.pkl")
    scl_p = os.path.join(models_dir, "quantum_feature_scaler.pkl")
    if not all(os.path.isfile(p) for p in (cnn_p, qml_p, pca_p, scl_p)):
        return None

    import joblib
    cnn = OSCC_CNN()
    cnn.load_state_dict(torch.load(cnn_p, map_location="cpu", weights_only=True))
    cnn.eval()

    hybrid = HybridQuantumClassifier()
    hybrid.load_state_dict(torch.load(qml_p, map_location="cpu", weights_only=True))
    hybrid.eval()

    pca = joblib.load(pca_p)
    scaler = joblib.load(scl_p)
    return {"cnn": cnn, "hybrid": hybrid, "pca": pca, "scaler": scaler}


# ------------------------------------------------------------------
# Legacy Colab artifacts (precomputed-feature inference, no CNN needed)
# ------------------------------------------------------------------
def load_legacy_artifacts(base_dir):
    """
    Load the artifacts produced by the original Colab run, stored in the
    project root: hybrid_qml_best.pth + cnn_pca_4_components.pkl +
    quantum_feature_scaler.pkl + quantum_input_features.npz +
    cnn_deep_features.npz + dataset_metadata.csv.

    Returns dict {hybrid, pca, scaler, Q, F, y, manifest} or None.
    'manifest' rows are in the same order as the npz arrays (verified:
    100% label agreement), with q_index = position inside its split.
    """
    import joblib
    import pandas as pd

    qml_p = os.path.join(base_dir, "hybrid_qml_best.pth")
    pca_p = os.path.join(base_dir, "cnn_pca_4_components.pkl")
    scl_p = os.path.join(base_dir, "quantum_feature_scaler.pkl")
    q_npz = os.path.join(base_dir, "quantum_input_features.npz")
    f_npz = os.path.join(base_dir, "cnn_deep_features.npz")
    meta_csv = os.path.join(base_dir, "dataset_metadata.csv")
    quar_csv = os.path.join(base_dir, "duplicate_quarantine_manifest.csv")

    need = [qml_p, pca_p, scl_p, q_npz, meta_csv, quar_csv]
    if not all(os.path.isfile(p) for p in need):
        return None

    hybrid = HybridQuantumClassifier()
    hybrid.load_state_dict(torch.load(qml_p, map_location="cpu",
                                      weights_only=True))
    hybrid.eval()
    pca = joblib.load(pca_p)
    scaler = joblib.load(scl_p)

    Q = np.load(q_npz)
    F = np.load(f_npz) if os.path.isfile(f_npz) else None

    df = pd.read_csv(meta_csv)
    df["rel"] = df["image_path"].str.replace(
        "/content/drive/MyDrive/Histopathological/", "", regex=False)
    quar = pd.read_csv(quar_csv)
    qset = set(quar["image_path"].str.replace(
        "/content/drive/MyDrive/Histopathological/", "", regex=False))
    clean = df[~df["rel"].isin(qset)].reset_index(drop=True)
    clean["q_index"] = clean.groupby("split").cumcount()

    return {
        "hybrid": hybrid, "pca": pca, "scaler": scaler,
        "Q": Q, "F": F, "manifest": clean,
    }


def predict_from_precomputed(legacy, q_index, split="test"):
    """
    Predict using precomputed quantum features from the Colab run.
    Returns dict like predict_pipeline (quantum part only).
    """
    key = f"Q_{split}"
    q_in = np.asarray(legacy["Q"][key][q_index:q_index + 1],
                      dtype=np.float32)
    qt = torch.tensor(q_in, dtype=torch.float32)
    with torch.no_grad():
        q_out = legacy["hybrid"].quantum(qt).numpy().ravel()
        qml_prob = float(torch.sigmoid(legacy["hybrid"](qt)).item())
    return {
        "qml_prob": qml_prob,
        "quantum_inputs": q_in.ravel(),
        "quantum_outputs": q_out,
    }


def load_mimic(models_dir):
    """Distilled CNN reproducing the original Colab features, if present."""
    p = os.path.join(models_dir, "mimic_cnn.pth")
    if not os.path.isfile(p):
        return None
    cnn = OSCC_CNN()
    cnn.load_state_dict(torch.load(p, map_location="cpu", weights_only=True))
    cnn.eval()
    return cnn


def predict_pipeline_mimic(mimic, legacy, pil_img):
    """
    New image -> mimic CNN -> ORIGINAL pca/scaler/hybrid (Colab model).
    Closest available reproduction of the original pipeline for novel images.
    """
    x = preprocess_image(pil_img)
    with torch.no_grad():
        f = mimic.features(x).numpy()
    f_pca = legacy["pca"].transform(f)
    q_in = legacy["scaler"].transform(f_pca).astype(np.float32)
    qt = torch.tensor(q_in, dtype=torch.float32)
    with torch.no_grad():
        q_out = legacy["hybrid"].quantum(qt).numpy().ravel()
        qml_prob = float(torch.sigmoid(legacy["hybrid"](qt)).item())
    return {
        "qml_prob": qml_prob,
        "features_128": f.ravel(),
        "pca_4": f_pca.ravel(),
        "quantum_inputs": q_in.ravel(),
        "quantum_outputs": q_out,
    }
