"""Independent numpy implementation of the browser's inductive GraphSAGE inference.
Writes gnn_reference.json for scripts/gnn-check.mjs and prints leave-one-out accuracy."""
import json
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent
m = json.loads((ROOT / "public/models/gnn.json").read_text())
X = np.array([n["x"] for n in m["nodes"]]); Hc = np.array([n["h"] for n in m["nodes"]]); y = np.array([n["c"] for n in m["nodes"]])
W1, b1, W2, b2 = (np.array(m[k]) for k in ("W1", "b1", "W2", "b2"))
Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)
def infer(i):
    q = X[i]; sim = Xn @ (q / (np.linalg.norm(q) + 1e-9)); sim[i] = -9
    nb = np.argsort(-sim)[: m["k"]]
    h1 = np.maximum(np.concatenate([q, X[nb].mean(0)]) @ W1 + b1, 0)
    o = np.concatenate([h1, Hc[nb].mean(0)]) @ W2 + b2
    e = np.exp(o - o.max()); return e / e.sum()
rng = np.random.default_rng(0); idx = rng.choice(len(X), 60, replace=False)
cases = [{"index": int(i), "probs": infer(i).tolist(), "pred": int(infer(i).argmax())} for i in idx]
(ROOT / "training/gnn_reference.json").write_text(json.dumps({"cases": cases}))
acc = np.mean([infer(i).argmax() == y[i] for i in range(len(X))])
print(f"leave-one-out inductive accuracy over all {len(X)} nodes: {acc:.4f}")
