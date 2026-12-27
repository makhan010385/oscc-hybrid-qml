# MQ-OSCC-QXAI — Hybrid Quantum–Classical OSCC Classifier

Binary classification of oral-cavity histopathology slides — **Normal
epithelium vs Oral Squamous Cell Carcinoma (OSCC)** — using a hybrid
quantum–classical pipeline with explainable AI.

## Pipeline

```
H&E slide (224×224) → CNN (3 conv blocks) → 128-d features
   → PCA(4) → MinMax scale [0, π] → AngleEmbedding (rotation-Y)
   → 4-qubit VQC (2× StronglyEntanglingLayers, PennyLane default.qubit)
   → ⟨Pauli-Z⟩ ×4 → dense head → OSCC probability
```

XAI: Grad-CAM (last conv block) · SHAP · LIME · Monte-Carlo dropout
uncertainty · calibration/reliability analysis.

## Results (Colab-trained hybrid QML, test set)

| Metric | Value |
|---|---|
| Accuracy | 78.0 % |
| ROC-AUC | 0.862 |
| Confusion matrix | [[14, 16], [11, 82]] |

## Streamlit app

**Run locally**

```bash
pip install -r requirements.txt
python -m streamlit run app.py
```

**Pages**: Overview (pipeline · hardware/software spec · paper summary) ·
Predict (upload any slide) · Dataset Gallery · Model Performance ·
Dataset Explorer.

**Deploy on Streamlit Cloud**: point at `app.py`; everything needed is in
the repo (models are ≤ 2 MB). `sample_images/` (20 slides) keeps the
gallery working without the full dataset.

## Model artifacts

| File | Role |
|---|---|
| `hybrid_qml_best.pth` | Trained hybrid quantum head (Colab) |
| `cnn_pca_4_components.pkl` | PCA 128 → 4 |
| `quantum_feature_scaler.pkl` | MinMax → [0, π] |
| `quantum_input_features.npz` | Precomputed 4-d quantum inputs |
| `cnn_deep_features.npz` | Precomputed 128-d CNN features |
| `models/mimic_cnn.pth` | CNN distilled to reproduce the original feature space (enables predictions on new uploads) |
| `models/cnn_feature_extractor.pth` | Locally retrained CNN baseline (PyTorch) |

## Repository layout

```
app.py                 Streamlit GUI
model_defs.py          model classes + inference / Grad-CAM / MC-dropout
train_pipeline.py      local retraining (PyTorch CNN + PennyLane QML)
distill_cnn.py         feature distillation onto the original CNN outputs
make_collage.py        16-image prediction collage for the paper
histopathological.py   original notebook, converted to local paths
sample_images/         20-slide demo subset (train/val/test stay local)
```

## Dataset

H&E-stained oral-cavity slides, Leica ICC50 HD microscope, 100× / 400×
magnifications, 230 patients — 1,224 originals (290 Normal / 934 OSCC) +
augmented variants (~5,192 total). A data-integrity audit quarantined 10
cross-split duplicate images (manifest only, originals untouched).

*Research demo — not a clinical diagnostic device.*
