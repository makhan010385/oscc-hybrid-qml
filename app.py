# -*- coding: utf-8 -*-
"""
app.py — Streamlit GUI for the MQ-OSCC Hybrid Quantum Classifier.

Two inference engines:
  * LEGACY — your existing Colab artifacts (root .pkl/.pth/.npz). Predictions
    for dataset images via precomputed quantum features. Works now, no CNN.
  * LOCAL  — models/ produced by `python train_pipeline.py` (PyTorch CNN
    replica). Enables Grad-CAM + predictions for arbitrary new uploads.

Local run:       streamlit run app.py
Streamlit Cloud: commit app.py, model_defs.py, requirements.txt and the
                 model files (root artifacts and/or ./models/).
"""

import json
import os

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import torch
from PIL import Image

from model_defs import (CLASSES, IMG_SIZE, gradcam_overlay, load_artifacts,
                        load_legacy_artifacts, load_mimic, mc_dropout_probs,
                        predict_from_precomputed, predict_pipeline,
                        predict_pipeline_mimic)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
MANIFEST_CSV = os.path.join(MODELS_DIR, "dataset_manifest.csv")
METRICS_JSON = os.path.join(MODELS_DIR, "model_metrics.json")

# ------------------------------------------------------------------
# Page config + styling
# ------------------------------------------------------------------
st.set_page_config(
    page_title="OSCC Hybrid Quantum Classifier",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .main-header {
        background: linear-gradient(120deg, #0f2027, #203a43, #2c5364);
        padding: 1.6rem 2rem; border-radius: 14px; color: white;
        margin-bottom: 1.2rem;
    }
    .main-header h1 { margin: 0; font-size: 1.9rem; }
    .main-header p  { margin: .3rem 0 0 0; opacity: .85; }
    .result-card {
        border-radius: 14px; padding: 1.1rem 1.3rem; text-align: center;
        color: white; margin-bottom: .6rem;
    }
    .result-oscc   { background: linear-gradient(135deg,#cb2d3e,#ef473a); }
    .result-normal { background: linear-gradient(135deg,#11998e,#38ef7d); }
    .result-card h2 { margin: 0; font-size: 1.6rem; }
    .result-card p  { margin: .2rem 0 0 0; opacity: .9; }
    .pipe-step {
        background: #f6f8fa; border: 1px solid #e1e4e8; border-radius: 10px;
        padding: .7rem .9rem; text-align: center; font-size: .9rem;
        color: #1a1a2e; min-height: 4.6rem;
    }
    .pipe-step b { color: #203a43; }
    .small-note { color: #666; font-size: .85rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="main-header">'
    "<h1>🔬 OSCC Hybrid Quantum Classifier</h1>"
    "<p>Oral Squamous Cell Carcinoma detection from H&amp;E histopathology — "
    "CNN feature extractor → PCA → 4-qubit variational quantum circuit</p>"
    "</div>",
    unsafe_allow_html=True,
)


# ------------------------------------------------------------------
# Cached resources
# ------------------------------------------------------------------
@st.cache_resource
def get_models():            # fresh local pipeline (models/) — optional
    return load_artifacts(MODELS_DIR)


@st.cache_resource
def get_legacy():            # your existing Colab artifacts (root files)
    return load_legacy_artifacts(BASE_DIR)


@st.cache_resource
def get_mimic():             # distilled CNN reproducing Colab features
    return load_mimic(MODELS_DIR)


def _find_local(rel):
    """Resolve a relative dataset path in BASE_DIR or sample_images/."""
    for root in (BASE_DIR, os.path.join(BASE_DIR, "sample_images")):
        p = os.path.join(root, rel)
        if os.path.isfile(p):
            return p
    return os.path.join(BASE_DIR, rel)


@st.cache_data
def get_manifest():
    if os.path.isfile(MANIFEST_CSV):
        df = pd.read_csv(MANIFEST_CSV)
        df["image_path"] = df.apply(
            lambda r: r["image_path"] if os.path.isfile(r["image_path"])
            else _find_local(os.path.join(r["split"], r["class"],
                                          r["filename"])), axis=1)
        return df
    records = []
    for split in ("train", "val", "test"):
        for cls in CLASSES:
            # prefer real folders; fall back to sample_images/ (cloud deploy)
            folder = os.path.join(BASE_DIR, split, cls)
            if not os.path.isdir(folder):
                folder = os.path.join(BASE_DIR, "sample_images", split, cls)
            if not os.path.isdir(folder):
                continue
            for name in sorted(os.listdir(folder)):
                if os.path.splitext(name)[1].lower() in (
                    ".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"
                ):
                    records.append({
                        "image_path": os.path.join(folder, name),
                        "filename": name, "split": split, "class": cls,
                        "label": 0 if cls == "Normal" else 1,
                    })
    return pd.DataFrame(records) if records else None


@st.cache_data
def get_metrics():
    if os.path.isfile(METRICS_JSON):
        with open(METRICS_JSON) as f:
            return json.load(f)
    return None


@st.cache_data
def get_lookup(_legacy):
    """filename -> (split, q_index, label) for precomputed features."""
    m = _legacy["manifest"].copy()
    m["local_path"] = m["rel"].apply(_find_local)
    m["exists"] = m["local_path"].apply(os.path.isfile)
    return m


models = get_models()
legacy = get_legacy()
mimic = get_mimic()
manifest = get_manifest()
metrics = get_metrics()
lookup = get_lookup(legacy) if legacy else None

# ------------------------------------------------------------------
# Sidebar
# ------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🧭 Navigation")
    page = st.radio(
        "Go to",
        ["🏠 Overview", "🔍 Predict (Upload)", "🖼️ Dataset Gallery",
         "📊 Model Performance", "🗂️ Dataset Explorer"],
        label_visibility="collapsed",
    )
    st.divider()
    threshold = st.slider("OSCC decision threshold", 0.05, 0.95, 0.50, 0.01,
                          help="Probability ≥ threshold → classified as OSCC")
    mc_passes = st.slider("MC-dropout passes (uncertainty)", 10, 100, 30, 5)
    st.divider()
    if legacy:
        st.success("✅ Colab artifacts loaded (hybrid QML + PCA + features)")
    if mimic is not None and legacy:
        st.success("✅ Distilled CNN loaded — Colab model works on new uploads")
    if models:
        st.success("✅ Local pipeline loaded (CNN + Grad-CAM enabled)")
    if not legacy and not models:
        st.error("❌ No model artifacts found")


def result_card(prob, thr, label="Hybrid QML"):
    is_oscc = prob >= thr
    cls, css = ("OSCC", "result-oscc") if is_oscc else ("Normal", "result-normal")
    st.markdown(
        f'<div class="result-card {css}"><h2>{cls}</h2>'
        f"<p>{label} · OSCC probability: {prob:.1%} · threshold: {thr:.2f}</p>"
        "</div>",
        unsafe_allow_html=True,
    )


def probability_gauge(prob, thr, title="OSCC probability"):
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=prob * 100,
        number={"suffix": "%", "font": {"size": 30}},
        title={"text": title},
        gauge={
            "axis": {"range": [0, 100]},
            "bar": {"color": "#2c5364"},
            "steps": [
                {"range": [0, thr * 100], "color": "#d3f2e3"},
                {"range": [thr * 100, 100], "color": "#f7d1d3"},
            ],
            "threshold": {"line": {"color": "black", "width": 3},
                          "thickness": 0.8, "value": thr * 100},
        },
    ))
    fig.update_layout(height=230, margin=dict(l=25, r=25, t=45, b=10))
    return fig


def quantum_tab(res, threshold, mc_passes, hybrid_model):
    tab_q, tab_u = st.tabs(["⚛️ Quantum features", "🎲 Uncertainty"])
    with tab_q:
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Encoded rotation angles** (AngleEmbedding input)")
            fig = px.bar(x=[f"q{i}" for i in range(4)],
                         y=res["quantum_inputs"],
                         labels={"x": "qubit", "y": "angle (rad)"},
                         range_y=[0, np.pi],
                         color_discrete_sequence=["#2c5364"])
            fig.update_layout(height=280, margin=dict(t=10))
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            st.markdown("**Measured ⟨Pauli-Z⟩ per qubit**")
            fig = px.bar(x=[f"q{i}" for i in range(4)],
                         y=res["quantum_outputs"],
                         labels={"x": "qubit", "y": "expectation"},
                         range_y=[-1, 1],
                         color_discrete_sequence=["#7b2c8f"])
            fig.update_layout(height=280, margin=dict(t=10))
            st.plotly_chart(fig, use_container_width=True)
    with tab_u:
        probs = mc_dropout_probs(hybrid_model, res["quantum_inputs"],
                                 n_passes=mc_passes)
        c1, c2 = st.columns([1, 2])
        c1.metric("Mean OSCC prob.", f"{probs.mean():.1%}")
        c1.metric("Std deviation", f"{probs.std():.4f}")
        c1.metric("95% range",
                  f"{np.percentile(probs, 2.5):.2f}–"
                  f"{np.percentile(probs, 97.5):.2f}")
        fig = px.histogram(probs, nbins=20, range_x=[0, 1],
                         labels={"value": "OSCC probability"},
                         color_discrete_sequence=["#2c5364"])
        fig.add_vline(x=threshold, line_dash="dash", line_color="red")
        fig.update_layout(height=280, showlegend=False, margin=dict(t=10))
        c2.plotly_chart(fig, use_container_width=True)
        st.caption("Monte-Carlo dropout: predictive spread over stochastic "
                   "forward passes — wider spread ⇒ less certain.")


# ==================================================================
# PAGE: OVERVIEW
# ==================================================================
if page == "🏠 Overview":
    st.subheader("Pipeline")
    cols = st.columns(6)
    steps = ["🖼️ <b>H&amp;E slide</b><br>224×224 RGB",
             "🧠 <b>CNN</b><br>128-d features",
             "📉 <b>PCA</b><br>128 → 4",
             "📏 <b>Scale</b><br>[0, π] angles",
             "⚛️ <b>4-qubit VQC</b><br>AngleEmb + StrongEnt",
             "🎯 <b>Dense head</b><br>OSCC prob."]
    for c, s in zip(cols, steps):
        c.markdown(f'<div class="pipe-step">{s}</div>', unsafe_allow_html=True)

    st.divider()
    if metrics:
        c1, c2, c3, c4, c5 = st.columns(5)
        m = metrics["hybrid_qml"]
        c1.metric("Hybrid QML Accuracy", f"{m['accuracy']:.1%}")
        c2.metric("Precision", f"{m['precision']:.1%}")
        c3.metric("Recall", f"{m['recall']:.1%}")
        c4.metric("F1-score", f"{m['f1']:.1%}")
        c5.metric("ROC-AUC", f"{m['roc_auc']:.3f}")
    elif legacy:
        st.info("Colab model loaded — live metrics on the *Model Performance* "
                "page are computed from your saved `quantum_input_features.npz`.")

    st.divider()
    left, right = st.columns([1.4, 1])
    with left:
        st.subheader("About")
        st.markdown(
            """
            **MQ-OSCC-QXAI** research pipeline, running locally:

            * **Task** — binary classification of oral-cavity histopathology:
              **Normal epithelium** vs **OSCC** (Oral Squamous Cell Carcinoma).
            * **Classical stage** — CNN (3 conv blocks + dense) extracts a
              128-d feature vector from each 224×224 image.
            * **Compression** — PCA → **4 components**; MinMax scaler maps
              them to rotation angles in **[0, π]**.
            * **Quantum stage** — 4-qubit variational circuit
              (`AngleEmbedding` + 2 `StronglyEntanglingLayers`, PennyLane
              `default.qubit`) → 4 Pauli-Z expectation values.
            * **Head** — small dense layer → OSCC probability.
            * **XAI** — Grad-CAM + Monte-Carlo dropout uncertainty.
            """
        )
    with right:
        st.subheader("Dataset")
        st.markdown(
            """
            H&E stained oral-cavity slides — Leica ICC50 HD microscope,
            100× / 400× magnifications, 230 patients.
            1,224 original images (290 Normal / 934 OSCC).
            """
        )
        if manifest is not None:
            st.dataframe(
                manifest.groupby(["split", "class"]).size()
                .unstack(fill_value=0),
                use_container_width=True,
            )

    # --------------------------------------------------------------
    # Hardware & Software specification (for the research paper)
    # --------------------------------------------------------------
    st.divider()
    st.subheader("⚙️ Experimental Environment")

    import importlib.metadata as _md
    import platform as _pf

    def _v(pkg):
        try:
            return _md.version(pkg)
        except Exception:
            return "—"

    col_hw, col_sw = st.columns(2)
    with col_hw:
        st.markdown("**Hardware**")
        st.table(pd.DataFrame({
            "Component": ["Processor", "Cores / Threads", "Memory (RAM)",
                          "GPU", "Accelerator used", "Storage"],
            "Specification": [
                "11th Gen Intel® Core™ i7-1165G7 @ 2.80 GHz",
                "4 cores / 8 threads",
                "16 GB DDR4",
                "NVIDIA T500 + Intel® Iris® Xe (integrated)",
                "CPU only — quantum simulation & CNN run on CPU",
                "SSD (local filesystem)"],
        }).set_index("Component"))
    with col_sw:
        st.markdown("**Software**")
        st.table(pd.DataFrame({
            "Component": ["Operating system", "Python", "PyTorch (CPU)",
                          "PennyLane", "scikit-learn", "NumPy / Pandas",
                          "Streamlit", "Plotly", "Also used"],
            "Specification": [
                f"{_pf.system()} {_pf.release()} (64-bit)",
                _pf.python_version(),
                _v("torch"),
                _v("pennylane"),
                _v("scikit-learn"),
                f"{_v('numpy')} / {_v('pandas')}",
                _v("streamlit"),
                _v("plotly"),
                "Pillow, Matplotlib, Seaborn, scikit-image, "
                "joblib, tqdm, OpenCV"],
        }).set_index("Component"))

    with st.expander("📄 Copy-ready text for the research paper"):
        paper_text = (
            "All experiments were conducted on a workstation equipped with an "
            "11th-generation Intel® Core™ i7-1165G7 processor (4 physical "
            "cores / 8 threads, 2.80 GHz base frequency), 16 GB of RAM, "
            "running Microsoft Windows 11 Pro (64-bit). Quantum-circuit "
            "simulation and CNN inference were executed entirely on the CPU; "
            "the available NVIDIA T500 GPU was not required, since the "
            "PennyLane default.qubit simulator and the compact CNN "
            "architecture operate efficiently on CPU.\n\n"
            "The initial data-quality audit and model prototyping were "
            "performed on Google Colab (cloud-hosted CPU runtime, "
            "TensorFlow/Keras for the classical CNN baseline); the final "
            "pipeline was reproduced locally using Python 3.11.9. The hybrid "
            "quantum-classical model was implemented with PennyLane 0.45.1 "
            "(default.qubit, 4-qubit simulator) and PyTorch 2.15.0. "
            "Preprocessing, PCA, MinMax scaling and evaluation metrics used "
            "scikit-learn 1.9.0, NumPy 2.4.6 and Pandas 3.0.5. "
            "Duplicate-detection used perceptual hashing (ImageHash) and "
            "SSIM (scikit-image 0.26.0); explainability used Grad-CAM "
            "(OpenCV), SHAP and LIME; the interactive interface was built "
            "with Streamlit 1.62.0 and Plotly 7.0.0."
        )
        st.text_area("Specification paragraph (edit as needed):",
                     value=paper_text, height=320)

    # --------------------------------------------------------------
    # Research paper: title, keywords, methodology + results
    # --------------------------------------------------------------
    st.divider()
    st.subheader("📄 Research Paper Summary")

    st.markdown("**Proposed title**")
    st.info(
        "MQ-OSCC-QXAI: A Hybrid Quantum–Classical Deep Learning Framework "
        "with Explainable AI for Oral Squamous Cell Carcinoma Detection in "
        "Histopathological Images"
    )

    st.markdown("**Keywords**")
    st.markdown(
        "Oral Squamous Cell Carcinoma (OSCC) · Quantum Machine Learning · "
        "Hybrid quantum–classical neural network · Histopathology image "
        "classification · Variational quantum circuit · PennyLane · Deep "
        "learning · Explainable AI · Grad-CAM · Monte-Carlo dropout "
        "uncertainty · Medical image analysis"
    )

    st.markdown("**Methodology — pipeline steps with results**")
    method_steps = [
        ("1. Dataset", "H&E-stained oral-cavity slides (Leica ICC50 HD; 100× "
         "and 400× magnifications; 230 patients): 1,224 originals "
         "(290 Normal / 934 OSCC) + augmented variants → 5,192 images "
         "(train 4,946 / val 120 / test 126)."),
        ("2. Data-integrity audit", "Perceptual-hash scan found 5 exact "
         "cross-split duplicate pairs → 10 images quarantined (manifest "
         "only, originals kept). Augmented-to-original lineage verified by "
         "pHash + SSIM + sliding-window tissue matching. ⚠️ Patient-level "
         "independence could not be verified (no patient IDs in metadata)."),
        ("3. Preprocessing", "Resize 224×224, scale pixels to [0, 1]; "
         "labels Normal = 0, OSCC = 1."),
        ("4. CNN baseline", "3 conv blocks (32/64/64→128 filters) → GAP → "
         "Dense(128) → Dropout(0.4) → sigmoid. Adam 1e-4, BCE, ≤30 epochs, "
         "batch 32, early stopping on val loss."),
        ("5. Feature extraction", "128-d deep-feature vector per image "
         "(penultimate dense layer)."),
        ("6. Quantum encoding", "PCA 128→4 components (>99% variance "
         "retained) → MinMax scale to [0, π] → AngleEmbedding rotation-Y on "
         "4 qubits."),
        ("7. Quantum circuit", "2× StronglyEntanglingLayers, Pauli-Z "
         "expectation per qubit (PennyLane default.qubit)."),
        ("8. Hybrid head", "Linear 4→16 → ReLU → Dropout(0.2) → Linear 16→1 "
         "+ sigmoid. BCEWithLogits, Adam 1e-3, 20 epochs, batch 16."),
        ("9. Results (test set)", "Hybrid QML: accuracy 78.0%, ROC-AUC "
         "0.862; confusion matrix [[14, 16], [11, 82]] — strong OSCC "
         "sensitivity, weaker Normal specificity. Local CPU reproduction "
         "(smaller split): QML 73.3% / CNN 68.3%."),
        ("10. Explainability", "Grad-CAM on last conv block highlights "
         "tissue regions; SHAP & LIME explain quantum-feature "
         "contributions."),
        ("11. Uncertainty & calibration", "30-pass Monte-Carlo dropout "
         "gives predictive spread; reliability diagram shows the model is "
         "over-confident on Normal cases."),
    ]
    for name, text in method_steps:
        st.markdown(f"**{name}** — {text}")

# ==================================================================
# PAGE: PREDICT (UPLOAD)
# ==================================================================
elif page == "🔍 Predict (Upload)":
    st.subheader("Upload a histopathology image")
    uploaded = st.file_uploader(
        "JPG / PNG / TIFF", type=["jpg", "jpeg", "png", "tif", "tiff", "bmp"])

    if uploaded is not None:
        pil_img = Image.open(uploaded)
        fname = uploaded.name

        used_engine = None
        res = None

        # Engine 1: distilled CNN + ORIGINAL Colab artifacts (closest to paper)
        if mimic is not None and legacy:
            res = predict_pipeline_mimic(mimic, legacy, pil_img)
            used_engine = "mimic"
        # Engine 2: fresh local pipeline (works for ANY image)
        elif models:
            res = predict_pipeline(models["cnn"], models["pca"],
                                   models["scaler"], models["hybrid"], pil_img)
            used_engine = "local"
        # Engine 3: precomputed features if the file is a known dataset image
        elif legacy and lookup is not None:
            hit = lookup[lookup["filename"] == fname]
            if len(hit):
                r = hit.iloc[0]
                res = predict_from_precomputed(legacy, int(r["q_index"]),
                                               r["split"])
                used_engine = "legacy"

        top = st.columns([1, 1.1])
        with top[0]:
            st.image(pil_img, caption=fname, use_container_width=True)
            st.caption(f"{pil_img.size[0]}×{pil_img.size[1]} px → "
                       f"resized to {IMG_SIZE}×{IMG_SIZE}")
        with top[1]:
            if res is not None:
                label_txt = {
                    "mimic": "Original Colab model (distilled CNN)",
                    "local": "Hybrid QML (local pipeline)",
                    "legacy": "Hybrid QML (Colab model, precomputed features)",
                }[used_engine]
                result_card(res["qml_prob"], threshold, label_txt)
                st.plotly_chart(probability_gauge(res["qml_prob"], threshold),
                                use_container_width=True)
                if "cnn_prob" in res:
                    st.metric("Standalone CNN prob.", f"{res['cnn_prob']:.1%}")
            else:
                st.warning(
                    "This image is not part of the precomputed dataset, and "
                    "the CNN feature extractor (`classical_cnn_best.keras`) "
                    "is not in this folder — so new images can't be "
                    "encoded yet. Upload a dataset image (same filename), "
                    "or run `python train_pipeline.py` once to enable "
                    "predictions for arbitrary uploads."
                )

        if res is not None:
            st.divider()
            gradcam_cnn = {"mimic": mimic,
                           "local": models["cnn"]}.get(used_engine)
            hybrid_for_tabs = (legacy["hybrid"] if used_engine in
                               ("mimic", "legacy") else models["hybrid"])
            if gradcam_cnn is not None:
                tab_cam, tab_rest = st.tabs(
                    ["🔥 Grad-CAM (XAI)", "⚛️ Quantum / Uncertainty"])
                with tab_cam:
                    with st.spinner("Computing Grad-CAM on last conv layer…"):
                        heat, overlay = gradcam_overlay(gradcam_cnn, pil_img)
                    c1, c2, c3 = st.columns(3)
                    c1.image(pil_img.resize((IMG_SIZE, IMG_SIZE)),
                             caption="Input", use_container_width=True)
                    c2.image((heat * 255).astype(np.uint8), caption="Heatmap",
                             use_container_width=True, clamp=True)
                    c3.image(overlay, caption="Overlay", use_container_width=True)
                with tab_rest:
                    quantum_tab(res, threshold, mc_passes, hybrid_for_tabs)
            else:
                quantum_tab(res, threshold, mc_passes, hybrid_for_tabs)

# ==================================================================
# PAGE: DATASET GALLERY
# ==================================================================
elif page == "🖼️ Dataset Gallery":
    if lookup is None:
        st.error("Precomputed features not found.")
        st.stop()

    st.subheader("Dataset images — true label vs hybrid-QML prediction")
    avail = lookup[lookup["exists"] & (lookup["split"] == "test")]
    splits_avail = ["test", "val", "train"]
    split_sel = st.radio("Split", splits_avail, horizontal=True)
    avail = lookup[(lookup["exists"]) & (lookup["split"] == split_sel)]
    class_sel = st.selectbox("Class", ["All"] + CLASSES)
    if class_sel != "All":
        avail = avail[avail["class"] == class_sel]

    if len(avail) == 0:
        st.info("No local images for this combination.")
        st.stop()

    choice = st.selectbox(
        "Pick an image", avail.index,
        format_func=lambda i: f"{avail.loc[i,'class']} — {avail.loc[i,'filename']}",
    )
    row = avail.loc[choice]
    pil_img = Image.open(row["local_path"])
    res = predict_from_precomputed(legacy, int(row["q_index"]), row["split"])

    c1, c2 = st.columns([1, 1.2])
    c1.image(pil_img, use_container_width=True)
    with c2:
        result_card(res["qml_prob"], threshold)
        pred = "OSCC" if res["qml_prob"] >= threshold else "Normal"
        if pred == row["class"]:
            st.success(f"✅ Correct — true label: {row['class']}")
        else:
            st.error(f"❌ Misclassified — true label: {row['class']}")
        st.plotly_chart(probability_gauge(res["qml_prob"], threshold),
                        use_container_width=True)
        if models:
            res_local = predict_pipeline(models["cnn"], models["pca"],
                                         models["scaler"], models["hybrid"],
                                         pil_img)
            st.metric("Local pipeline (retrained) prob.",
                      f"{res_local['qml_prob']:.1%}")

    st.divider()
    quantum_tab(res, threshold, mc_passes, legacy["hybrid"])

# ==================================================================
# PAGE: MODEL PERFORMANCE
# ==================================================================
elif page == "📊 Model Performance":
    st.subheader("Test-set metrics")

    if legacy:
        from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                                     recall_score, roc_auc_score, roc_curve)
        q_test = np.asarray(legacy["Q"]["Q_test"], dtype=np.float32)
        y_test = np.asarray(legacy["Q"]["y_test"], dtype=int)
        with torch.no_grad():
            p = torch.sigmoid(
                legacy["hybrid"](torch.tensor(q_test))).numpy()
        y_pred = (p >= threshold).astype(int)
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Accuracy", f"{accuracy_score(y_test, y_pred):.1%}")
        c2.metric("Precision", f"{precision_score(y_test, y_pred, zero_division=0):.1%}")
        c3.metric("Recall", f"{recall_score(y_test, y_pred, zero_division=0):.1%}")
        c4.metric("F1", f"{f1_score(y_test, y_pred, zero_division=0):.1%}")
        c5.metric("ROC-AUC", f"{roc_auc_score(y_test, p):.3f}")
        st.caption(f"Hybrid QML (your Colab model) on {len(y_test)} test "
                   f"samples · threshold {threshold:.2f}")

        c1, c2 = st.columns(2)
        with c1:
            from sklearn.metrics import confusion_matrix
            cm = confusion_matrix(y_test, y_pred)
            fig = px.imshow(cm, text_auto=True, color_continuous_scale="Blues",
                            x=CLASSES, y=CLASSES,
                            labels=dict(x="Predicted", y="True"),
                            title="Confusion matrix")
            fig.update_layout(height=380)
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            fpr, tpr, _ = roc_curve(y_test, p)
            fig = px.area(x=fpr, y=tpr,
                          labels=dict(x="False Positive Rate",
                                      y="True Positive Rate"),
                          title=f"ROC curve (AUC={roc_auc_score(y_test, p):.3f})")
            fig.add_shape(type="line", x0=0, y0=0, x1=1, y1=1,
                          line=dict(dash="dash", color="grey"))
            fig.update_layout(height=380)
            st.plotly_chart(fig, use_container_width=True)

    if metrics:
        st.divider()
        st.subheader("Local pipeline (retrained) metrics")
        rows = []
        for key, name in (("cnn", "Classical CNN"), ("hybrid_qml", "Hybrid QML")):
            m = metrics[key]
            rows.append({"Model": name, "Accuracy": m["accuracy"],
                         "Precision": m["precision"], "Recall": m["recall"],
                         "F1": m["f1"], "ROC-AUC": m["roc_auc"]})
        st.dataframe(pd.DataFrame(rows).set_index("Model").style.format("{:.4f}"),
                     use_container_width=True)
        c1, c2 = st.columns(2)
        cm_png = os.path.join(MODELS_DIR, "Confusion_Matrix_CNN_vs_QML.png")
        roc_png = os.path.join(MODELS_DIR, "ROC_CNN_vs_QML.png")
        if os.path.isfile(cm_png):
            c1.image(cm_png, caption="Confusion matrices", use_container_width=True)
        if os.path.isfile(roc_png):
            c2.image(roc_png, caption="ROC curves", use_container_width=True)

    st.divider()
    st.subheader("Saved research figures")
    figs = [f for f in ("Test_Predictions_Collage.png",
                        "CNN_vs_Hybrid_QML_Comparison.png",
                        "GradCAM_Correct_OSCC.png",
                        "Hybrid_QML_Reliability_Diagram.png",
                        "SHAP_Hybrid_QML_Summary.png",
                        "Confusion_Matrix_CNN_vs_QML.png")
            if os.path.isfile(os.path.join(BASE_DIR, f))]
    cols = st.columns(min(3, len(figs)) or 1)
    for i, f in enumerate(figs):
        cols[i % 3].image(os.path.join(BASE_DIR, f), caption=f,
                          use_container_width=True)

# ==================================================================
# PAGE: DATASET EXPLORER
# ==================================================================
elif page == "🗂️ Dataset Explorer":
    if manifest is None:
        st.warning("No dataset folders found (train/val/test). On Streamlit "
                   "Cloud, deploy only the model files — this page needs "
                   "local images.")
        st.stop()

    st.subheader("Split × class distribution")
    dist = manifest.groupby(["split", "class"]).size().reset_index(name="count")
    fig = px.bar(dist, x="split", y="count", color="class", barmode="group",
                 color_discrete_map={"Normal": "#38a1ef", "OSCC": "#ef473a"},
                 text="count")
    fig.update_layout(height=350)
    st.plotly_chart(fig, use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Magnification (from filename)")
        def mag(n):
            n = n.lower()
            return "100x" if "100x" in n else ("400x" if "400x" in n
                                               else "aug/unknown")
        mag_df = manifest.assign(mag=manifest["filename"].map(mag)) \
                         .groupby("mag").size().reset_index(name="count")
        st.plotly_chart(px.pie(mag_df, names="mag", values="count", hole=0.45),
                        use_container_width=True)
    with c2:
        st.subheader("Augmented share")
        aug = manifest.assign(aug=manifest["filename"].str.startswith("aug_")) \
                      .groupby(["split", "aug"]).size().reset_index(name="count")
        st.plotly_chart(px.bar(aug, x="split", y="count", color="aug",
                               barmode="stack",
                               color_discrete_map={True: "#f0a202",
                                                   False: "#2c5364"}),
                        use_container_width=True)

    st.divider()
    st.subheader("Sample gallery")
    c1, c2 = st.columns(2)
    split_sel = c1.selectbox("Split", ["train", "val", "test"])
    class_sel = c2.selectbox("Class", CLASSES)
    subset = manifest[(manifest["split"] == split_sel)
                      & (manifest["class"] == class_sel)]
    if len(subset):
        sample = subset.sample(min(8, len(subset)), random_state=0)
        cols = st.columns(4)
        for i, (_, r) in enumerate(sample.iterrows()):
            try:
                cols[i % 4].image(Image.open(r["image_path"]),
                                  caption=r["filename"],
                                  use_container_width=True)
            except Exception:
                pass
    else:
        st.info("No images for this combination.")

# ==================================================================
# Footer
# ==================================================================
st.divider()
st.markdown(
    '<div class="small-note">MQ-OSCC-QXAI research demo — for research '
    "purposes only, not a clinical diagnostic device.</div>",
    unsafe_allow_html=True,
)
