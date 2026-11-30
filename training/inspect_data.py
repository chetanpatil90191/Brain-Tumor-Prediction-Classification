"""Builds a montage of sample images (one row per class) and prints pixel stats,
so the dataset can be eyeballed before trusting a classifier on it."""

import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CLASSES = ["Glioma", "Meningioma", "Normal", "Pituitary"]
TILE = 160
PER_CLASS = 4

rows = []
stats = {}

for label in CLASSES:
    folder = next(p for p in ROOT.iterdir() if p.is_dir() and p.name.startswith("512") and label in p.name)
    files = sorted(folder.rglob("*.jpg"))
    picks = [files[0], files[len(files) // 3], files[2 * len(files) // 3], files[-1]]

    tiles = []
    means, stds, bright = [], [], []
    for f in picks:
        bgr = cv2.imread(str(f), cv2.IMREAD_COLOR)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        means.append(float(gray.mean()))
        stds.append(float(gray.std()))
        bright.append(float((gray > 200).mean()))
        tiles.append(cv2.resize(bgr, (TILE, TILE), interpolation=cv2.INTER_AREA))

    stats[label] = {
        "mean_intensity": round(float(np.mean(means)), 1),
        "std_intensity": round(float(np.mean(stds)), 1),
        "fraction_bright_px": round(float(np.mean(bright)), 4),
        "n_images": len(files),
    }
    rows.append(np.hstack(tiles))

montage = np.vstack(rows)
out = Path(__file__).resolve().parent.parent / "training" / "dataset_montage.png"
cv2.imwrite(str(out), montage)
print("wrote", out)
print(json.dumps(stats, indent=2))
