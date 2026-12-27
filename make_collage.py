# -*- coding: utf-8 -*-
"""
make_collage.py — 4x4 collage of test images with true label, prediction
and OSCC probability, using the saved Colab hybrid-QML model
(precomputed quantum features from quantum_input_features.npz).

Output: Test_Predictions_Collage.png  (300 dpi, paper-ready)
"""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from model_defs import load_legacy_artifacts, predict_from_precomputed

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE_DIR, "Test_Predictions_Collage.png")
N = 16
THRESHOLD = 0.5

legacy = load_legacy_artifacts(BASE_DIR)
man = legacy["manifest"]
man["local_path"] = man["rel"].apply(lambda r: os.path.join(BASE_DIR, r))
test = man[(man["split"] == "test")
           & man["local_path"].apply(os.path.isfile)].reset_index(drop=True)

rng = np.random.default_rng(42)
n_oscc = (test["label"] == 1).sum()
take = []
for lab, k in ((1, 10), (0, 6)):          # 10 OSCC + 6 Normal ~ class ratio
    idx = np.where(test["label"].to_numpy() == lab)[0]
    take.extend(rng.choice(idx, size=min(k, len(idx)), replace=False))
sel = test.iloc[np.array(take)[:N]]

fig, axes = plt.subplots(4, 4, figsize=(14, 14))
correct = 0
used = 0

for ax, (_, row) in zip(axes.ravel(), sel.iterrows()):
    img = Image.open(row["local_path"]).convert("RGB")
    res = predict_from_precomputed(legacy, int(row["q_index"]), "test")
    prob = res["qml_prob"]
    pred = "OSCC" if prob >= THRESHOLD else "Normal"
    ok = pred == row["class"]
    correct += ok
    used += 1
    color = "#1a9850" if ok else "#d73027"

    ax.imshow(img)
    ax.set_title(f"True: {row['class']} | Pred: {pred}\n"
                 f"OSCC prob: {prob:.2f}",
                 fontsize=9, color=color, fontweight="bold")
    ax.axis("off")

for ax in axes.ravel()[used:]:
    ax.axis("off")

acc = correct / used
fig.suptitle(f"Hybrid Quantum Model — test predictions  "
             f"(shown accuracy: {correct}/{used} = {acc:.1%})",
             fontsize=15, fontweight="bold")
fig.tight_layout(rect=[0, 0, 1, 0.97])
fig.savefig(OUT, dpi=300, bbox_inches="tight")
print("saved:", OUT, "| accuracy on shown:", f"{correct}/{used}")
