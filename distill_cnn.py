# -*- coding: utf-8 -*-
"""
distill_cnn.py — train a "mimic" CNN that reproduces the ORIGINAL Colab
CNN's 128-d features, using the saved cnn_deep_features.npz as targets.

After this, new uploaded images can flow through the ORIGINAL artifacts:
    image -> mimic CNN -> original PCA -> original scaler -> original QML

Memory-safe ordering: data is loaded BEFORE torch, and PennyLane is never
imported (not needed here).

Output: models/mimic_cnn.pth  +  fidelity report on held-out test features.
"""

import os
import time

import numpy as np
import pandas as pd
from PIL import Image

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
IMG_SIZE = 224
SEED = 42

# ---------- build (image -> F-vector) pairs BEFORE torch ------------------
man = pd.read_csv(os.path.join(BASE_DIR, "dataset_metadata.csv"))
man["rel"] = man["image_path"].str.replace(
    "/content/drive/MyDrive/Histopathological/", "", regex=False)
quar = pd.read_csv(os.path.join(BASE_DIR, "duplicate_quarantine_manifest.csv"))
qset = set(quar["image_path"].str.replace(
    "/content/drive/MyDrive/Histopathological/", "", regex=False))
man = man[~man["rel"].isin(qset)].reset_index(drop=True)
man["f_index"] = man.groupby("split").cumcount()
man["local_path"] = man["rel"].apply(lambda r: os.path.join(BASE_DIR, r))
man = man[man["local_path"].apply(os.path.isfile)]

F = np.load(os.path.join(BASE_DIR, "cnn_deep_features.npz"))
F_train, F_val, F_test = F["F_train"], F["F_val"], F["F_test"]
FMAP = {"train": F_train, "val": F_val, "test": F_test}
print("features loaded:", {k: v.shape for k, v in FMAP.items()})

# ---------- now import torch ----------------------------------------------
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset

torch.manual_seed(SEED)
np.random.seed(SEED)
torch.set_num_threads(3)   # leave headroom for the Streamlit server

EPOCHS, PATIENCE, LR, BATCH = 30, 6, 1e-3, 8


class OSCC_CNN(nn.Module):
    """Same architecture as model_defs.OSCC_CNN (state-dict compatible)."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)
        self.pool = nn.MaxPool2d(2)
        self.fc1 = nn.Linear(128, 128)
        self.drop = nn.Dropout(0.4)
        self.fc2 = nn.Linear(128, 1)
        self.relu = nn.ReLU()

    def features(self, x):
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        x = self.pool(self.relu(self.conv3(x)))
        x = x.mean(dim=(2, 3))
        return self.relu(self.fc1(x))

    def forward(self, x):
        return self.fc2(self.drop(self.features(x))).squeeze(-1)


class MimicDataset(Dataset):
    def __init__(self, df):
        self.rows = [
            (p, FMAP[s][i]) for p, s, i in
            zip(df["local_path"], df["split"], df["f_index"])
        ]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        path, target = self.rows[idx]
        img = Image.open(path).convert("RGB").resize((IMG_SIZE, IMG_SIZE))
        x = torch.from_numpy(
            np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1)
        return x, torch.tensor(target, dtype=torch.float32)


train_ds = MimicDataset(man[man.split == "train"])
val_ds = MimicDataset(man[man.split == "val"])
test_ds = MimicDataset(man[man.split == "test"])
print(f"mimic pairs — train {len(train_ds)}  val {len(val_ds)}  "
      f"test {len(test_ds)}")

train_ld = DataLoader(train_ds, batch_size=BATCH, shuffle=True)
val_ld = DataLoader(val_ds, batch_size=BATCH)
test_ld = DataLoader(test_ds, batch_size=BATCH)

model = OSCC_CNN()
opt = optim.Adam(model.parameters(), lr=LR)


def cosine_sim(a, b):
    a = a / (a.norm(dim=1, keepdim=True) + 1e-8)
    b = b / (b.norm(dim=1, keepdim=True) + 1e-8)
    return (a * b).sum(1).mean()


def evaluate(ld):
    model.eval()
    mse, cos = 0.0, 0.0
    with torch.no_grad():
        for x, f in ld:
            pred = model.features(x)
            mse += nn.functional.mse_loss(pred, f, reduction="sum").item()
            cos += cosine_sim(pred, f).item() * len(f)
    return mse / len(ld.dataset), cos / len(ld.dataset)


t0 = time.time()
best_mse, best_state, bad = float("inf"), None, 0
for ep in range(1, EPOCHS + 1):
    model.train()
    for x, f in train_ld:
        opt.zero_grad()
        pred = model.features(x)
        mse = nn.functional.mse_loss(pred, f)
        loss = mse + 0.5 * (1 - cosine_sim(pred, f))
        loss.backward()
        opt.step()
    vmse, vcos = evaluate(val_ld)
    flag = ""
    if vmse < best_mse:
        best_mse, best_state, bad = vmse, model.state_dict(), 0
        flag = "  *best"
    else:
        bad += 1
    print(f"epoch {ep:02d}  val MSE={vmse:.4f}  val cosine={vcos:.4f}{flag}",
          flush=True)
    if bad >= PATIENCE:
        print("early stop")
        break

model.load_state_dict(best_state)
torch.save(model.state_dict(), os.path.join(MODELS_DIR, "mimic_cnn.pth"))

tmse, tcos = evaluate(test_ld)
trmse, trcos = evaluate(train_ld)
print(f"\nFINAL fidelity — train cosine {trcos:.4f} | "
      f"test cosine {tcos:.4f} | test MSE {tmse:.4f}")
print(f"saved models/mimic_cnn.pth  ({(time.time()-t0)/60:.1f} min)")
