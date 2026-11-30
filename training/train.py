"""Trains a real 4-class brain-tumour CNN on the local MRI folders, evaluates it
honestly on a held-out split, and exports an ONNX model that also emits a true
Grad-CAM map for browser inference.

Outputs (into ../public/models):
    brain-tumor-cnn.onnx   logits + per-class Grad-CAM maps
    labels.json            class names, input size, normalisation constants
    metrics.json           held-out accuracy, per-class report, confusion matrix
    predictions.csv        one row per dataset image: true vs predicted class
"""

import csv
import json
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "public" / "models"
OUT_DIR.mkdir(parents=True, exist_ok=True)
CHECKPOINT = Path(__file__).resolve().parent / "checkpoint.pt"

CLASSES = ["Glioma", "Meningioma", "Normal", "Pituitary"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}

IMG_SIZE = 128
BATCH_SIZE = 32
EPOCHS = 30
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
PATIENCE = 6
SEED = 1337
VAL_FRACTION, TEST_FRACTION = 0.15, 0.15

# ImageNet statistics - replicated exactly in the browser.
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

cv2.setNumThreads(4)
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(4)


def find_images():
    """Each class lives in a folder whose name starts with the class name."""
    samples = []
    for path in ROOT.iterdir():
        if not path.is_dir() or not path.name.startswith("512"):
            continue
        label = next((c for c in CLASSES if c in path.name), None)
        if label is None:
            continue
        for file in sorted(path.rglob("*.jpg")):
            samples.append((file, label))
    return samples


def load_raw(path):
    """BGR uint8 -> RGB HWC float32 in [0, 1] at IMG_SIZE."""
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"could not read {path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    rgb = cv2.resize(rgb, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    return rgb.astype(np.float32) / 255.0


def to_tensor(hwc):
    """Normalise [0,1] HWC to NCHW float32. Mirrored exactly in the browser."""
    x = (hwc - MEAN) / STD
    return np.ascontiguousarray(np.transpose(x, (2, 0, 1)))


class MRIDataset(Dataset):
    def __init__(self, rows, train):
        self.rows = rows
        self.train = train

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        path, label = self.rows[i]
        img = load_raw(path)

        if self.train:
            # Augmentation happens in [0, 1] pixel space, before normalisation.
            # 90 degree rotations and flips are label preserving for axial slices.
            k = random.randint(0, 3)
            if k:
                img = np.rot90(img, k, axes=(0, 1))
            if random.random() < 0.5:
                img = img[:, ::-1, :]
            if random.random() < 0.5:
                img = img[::-1, :, :]
            img = np.ascontiguousarray(img)

            angle = random.uniform(-15, 15)
            scale = random.uniform(0.92, 1.08)
            shift = random.uniform(-0.06, 0.06)
            matrix = cv2.getRotationMatrix2D((IMG_SIZE / 2, IMG_SIZE / 2), angle, scale)
            matrix[0, 2] += shift * IMG_SIZE
            matrix[1, 2] += shift * IMG_SIZE
            img = cv2.warpAffine(img, matrix, (IMG_SIZE, IMG_SIZE), flags=cv2.INTER_LINEAR)

            brightness = random.uniform(0.85, 1.15)
            contrast = random.uniform(0.85, 1.15)
            img = np.clip((img - 0.5) * contrast + 0.5, 0.0, 1.0) * brightness
            img = np.clip(img, 0.0, 1.0)

        return torch.from_numpy(to_tensor(img)), CLASS_TO_IDX[label]


class BrainTumorCNN(nn.Module):
    """Compact CNN. The first stride-2 conv keeps CPU training affordable."""

    def __init__(self, num_classes=4):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
        )
        self.classifier = nn.Linear(256, num_classes)

    def forward(self, x):
        feats = self.features(x)
        return self.classifier(feats.mean(dim=(2, 3)))


class ExportModel(nn.Module):
    """Logits plus a true Grad-CAM map.

    The network ends in global average pooling, so d(logit_c)/d(A_k) = W[c,k]/(H*W)
    and the Grad-CAM channel weights collapse to exactly the classifier weights
    W[c,k]. That map is therefore computed inside the graph as a 1x1 convolution.
    """

    def __init__(self, model, num_classes=4):
        super().__init__()
        self.model = model
        self.num_classes = num_classes

    def forward(self, x):
        feats = self.model.features(x)
        logits = self.model.classifier(feats.mean(dim=(2, 3)))
        weights = self.model.classifier.weight.view(self.num_classes, -1, 1, 1)
        cam = F.relu(F.conv2d(feats, weights))
        return logits, cam


def stratified_split(rows):
    by_class = {}
    for row in rows:
        by_class.setdefault(row[1], []).append(row)
    train, val, test = [], [], []
    for label in sorted(by_class):
        items = list(by_class[label])
        random.shuffle(items)
        n = len(items)
        n_test = int(n * TEST_FRACTION)
        n_val = int(n * VAL_FRACTION)
        test += items[:n_test]
        val += items[n_test:n_test + n_val]
        train += items[n_test + n_val:]
    return train, val, test


def evaluate(model, loader, rows, device):
    model.eval()
    correct = 0
    per_class_correct = {c: 0 for c in CLASSES}
    per_class_total = {c: 0 for c in CLASSES}
    confusion = np.zeros((len(CLASSES), len(CLASSES)), dtype=int)
    records = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            logits = model(images)
            probs = F.softmax(logits, dim=1)
            preds = probs.argmax(dim=1)

            for i in range(labels.shape[0]):
                true_label = CLASSES[labels[i].item()]
                pred_idx = preds[i].item()
                pred_label = CLASSES[pred_idx]
                confidence = float(probs[i, pred_idx].item())
                correct += int(pred_idx == labels[i].item())
                per_class_total[true_label] += 1
                if pred_idx == labels[i].item():
                    per_class_correct[true_label] += 1
                confusion[CLASS_TO_IDX[true_label], pred_idx] += 1
                records.append((rows[len(records)][0], true_label, pred_label, confidence))

    total = sum(per_class_total.values())
    return {
        "accuracy": correct / total if total else 0.0,
        "per_class": {
            c: {
                "accuracy": per_class_correct[c] / per_class_total[c] if per_class_total[c] else 0.0,
                "support": per_class_total[c],
            }
            for c in CLASSES
        },
        "confusion_matrix": confusion.tolist(),
        "records": records,
    }


def main():
    device = torch.device("cpu")
    export_only = "--export-only" in sys.argv

    rows = find_images()
    print(f"found {len(rows)} images across {len(CLASSES)} classes")
    for label in CLASSES:
        print(f"  {label:12s} {sum(1 for r in rows if r[1] == label)}")

    train_rows, val_rows, test_rows = stratified_split(rows)
    print(f"split: train {len(train_rows)}  val {len(val_rows)}  test {len(test_rows)}")

    val_loader = DataLoader(MRIDataset(val_rows, train=False), batch_size=BATCH_SIZE, num_workers=0)
    test_loader = DataLoader(MRIDataset(test_rows, train=False), batch_size=BATCH_SIZE, num_workers=0)

    model = BrainTumorCNN().to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"model parameters: {total_params:,}")

    best_val = -1.0
    best_epoch = 0
    history = []

    if export_only:
        if not CHECKPOINT.exists():
            raise SystemExit(f"no checkpoint at {CHECKPOINT}; run without --export-only first")
        blob = torch.load(CHECKPOINT, map_location=device, weights_only=False)
        model.load_state_dict(blob["state_dict"])
        best_val = blob["val_accuracy"]
        best_epoch = blob["epoch"]
        history = blob["history"]
        print(f"loaded checkpoint from epoch {best_epoch} (val {best_val:.4f}) - export only")
    else:
        train_ds = MRIDataset(train_rows, train=True)
        train_loader = DataLoader(
            train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, drop_last=False
        )

        criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
        optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=LEARNING_RATE, total_steps=EPOCHS * len(train_loader), pct_start=0.2
        )

        best_state = None
        stale = 0

        for epoch in range(1, EPOCHS + 1):
            model.train()
            started = time.time()
            running = 0.0
            seen = 0
            train_correct = 0
            for images, labels in train_loader:
                images, labels = images.to(device), labels.to(device)
                optimizer.zero_grad()
                logits = model(images)
                loss = criterion(logits, labels)
                loss.backward()
                optimizer.step()
                scheduler.step()
                running += loss.item() * labels.shape[0]
                train_correct += (logits.argmax(dim=1) == labels).sum().item()
                seen += labels.shape[0]

            train_loss = running / seen
            train_acc = train_correct / seen
            val_stats = evaluate(model, val_loader, val_rows, device)
            val_acc = val_stats["accuracy"]
            history.append({
                "epoch": epoch,
                "train_loss": round(train_loss, 4),
                "train_accuracy": round(train_acc, 4),
                "val_accuracy": round(val_acc, 4),
            })
            print(
                f"epoch {epoch:2d}/{EPOCHS}  loss {train_loss:.4f}  train_acc {train_acc:.4f}  "
                f"val_acc {val_acc:.4f}  ({time.time() - started:.1f}s)"
            )

            if val_acc > best_val:
                best_val = val_acc
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
                best_epoch = epoch
                stale = 0
            else:
                stale += 1
                if stale >= PATIENCE:
                    print(f"early stopping at epoch {epoch}")
                    break

        if best_state is not None:
            model.load_state_dict(best_state)
        torch.save(
            {"state_dict": model.state_dict(), "val_accuracy": best_val,
             "epoch": best_epoch, "history": history},
            CHECKPOINT,
        )
        print(f"saved checkpoint -> {CHECKPOINT}")
        print(f"restored best epoch {best_epoch} (val {best_val:.4f})")

    test_stats = evaluate(model, test_loader, test_rows, device)
    print(f"\nHELD-OUT TEST ACCURACY: {test_stats['accuracy']:.4f}")
    print("per class:")
    for c in CLASSES:
        stats = test_stats["per_class"][c]
        print(f"  {c:12s} {stats['accuracy']:.4f}  (n={stats['support']})")

    export = ExportModel(model, num_classes=len(CLASSES)).to(device).eval()
    dummy = torch.zeros(1, 3, IMG_SIZE, IMG_SIZE)
    onnx_path = OUT_DIR / "brain-tumor-cnn.onnx"
    torch.onnx.export(
        export,
        dummy,
        str(onnx_path),
        input_names=["input"],
        output_names=["logits", "gradcam"],
        opset_version=17,
        do_constant_folding=True,
    )
    print(f"\nexported {onnx_path} ({onnx_path.stat().st_size / 1024:.0f} KB)")

    import onnxruntime as ort
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    logits_out, cam_out = session.run(None, {"input": dummy.numpy()})
    print(f"onnx check -> logits {logits_out.shape}, gradcam {cam_out.shape}")

    (OUT_DIR / "labels.json").write_text(
        json.dumps(
            {
                "classes": CLASSES,
                "input_size": IMG_SIZE,
                "mean": MEAN.tolist(),
                "std": STD.tolist(),
            },
            indent=2,
        )
    )

    (OUT_DIR / "metrics.json").write_text(
        json.dumps(
            {
                "test_accuracy": test_stats["accuracy"],
                "val_accuracy": best_val,
                "best_epoch": best_epoch,
                "parameters": total_params,
                "per_class": test_stats["per_class"],
                "confusion_matrix": test_stats["confusion_matrix"],
                "history": history,
            },
            indent=2,
        )
    )

    all_rows = train_rows + val_rows + test_rows
    by_path = {str(r[0]): r for r in all_rows}
    full_stats = evaluate(
        model,
        DataLoader(MRIDataset(all_rows, train=False), batch_size=BATCH_SIZE),
        all_rows,
        device,
    )
    with (OUT_DIR / "predictions.csv").open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["file", "true_class", "predicted_class", "confidence", "correct"])
        for path, true_label, pred_label, confidence in full_stats["records"]:
            writer.writerow([
                Path(path).name,
                true_label,
                pred_label,
                f"{confidence:.4f}",
                "yes" if true_label == pred_label else "no",
            ])
    full_correct = sum(1 for r in full_stats["records"] if r[1] == r[2])
    print(f"wrote predictions.csv for {len(full_stats['records'])} images "
          f"({full_correct / len(full_stats['records']):.4f} agreement overall)")
    print(f"done ({len(by_path)} unique files in dataset)")


if __name__ == "__main__":
    main()
