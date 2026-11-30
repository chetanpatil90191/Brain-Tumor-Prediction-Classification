"""Cross-checks the browser classifier against PyTorch on the same images.

Reads dist/e2e-predictions.json (written by scripts/e2e.mjs) and confirms the
ONNX Runtime Web path in the browser reproduces the PyTorch forward pass. If the
browser preprocessing ever drifts from training, this fails.

    python training/verify_browser_parity.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train import (  # noqa: E402
    CHECKPOINT,
    CLASSES,
    IMG_SIZE,
    MEAN,
    STD,
    BrainTumorCNN,
    load_raw,
    to_tensor,
)

# Labels must match exactly. Probabilities are allowed a small delta because the
# browser resizes with the canvas high-quality filter while training used
# cv2.INTER_AREA - a different kernel over the same pixels. Observed spread is
# under 0.8pp; a genuine preprocessing bug (channel order, normalisation order,
# wrong input size) flips labels and produces multi-point deltas.
TOLERANCE_PP = 1.5


def main():
    payload = Path(__file__).resolve().parent.parent / "dist" / "e2e-predictions.json"
    if not payload.exists():
        raise SystemExit(f"{payload} not found - run `node scripts/e2e.mjs` first")

    rows = json.loads(payload.read_text())
    if not rows:
        raise SystemExit("no browser predictions to compare")

    device = torch.device("cpu")
    model = BrainTumorCNN().to(device)
    blob = torch.load(CHECKPOINT, map_location=device, weights_only=False)
    model.load_state_dict(blob["state_dict"])
    model.eval()

    print(f"comparing {len(rows)} browser predictions against PyTorch\n")
    mismatches = 0
    worst = 0.0

    with torch.no_grad():
        for row in rows:
            path = Path(row["file"])
            tensor = torch.from_numpy(to_tensor(load_raw(path))).unsqueeze(0)
            probs = F.softmax(model(tensor), dim=1)[0].numpy()
            py_label = CLASSES[int(probs.argmax())]
            py_prob = float(probs.max()) * 100

            label_ok = py_label == row["browser"]
            prob_delta = abs(py_prob - row["browserProb"])
            worst = max(worst, prob_delta)

            status = "ok  " if label_ok and prob_delta <= TOLERANCE_PP else "FAIL"
            if status == "FAIL":
                mismatches += 1

            print(
                f"{status} {path.name:<26} browser={row['browser']:<11} {row['browserProb']:5.1f}%"
                f"   pytorch={py_label:<11} {py_prob:5.1f}%   delta={prob_delta:.2f}pp"
            )

    print()
    if mismatches:
        print(f"{mismatches} MISMATCH(ES) - browser preprocessing differs from training")
        return 1
    print(
        f"all {len(rows)} predicted labels match; "
        f"largest probability delta {worst:.2f}pp (tolerance {TOLERANCE_PP}pp)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
