"""Trains a real 2-layer GraphSAGE (mean aggregator) on a patient-similarity graph.

Nodes   : every dataset image, described by the CNN's own outputs (4 logits + 4x8x8
          Grad-CAM maps = 260 values, L2-normalised per block).
Edges   : symmetric k-NN (k=5) by cosine similarity of those features.
Task    : transductive 4-class node classification on a stratified 60/20/20 node split.
Baselines: MLP on the same features, plain k-NN vote, and the CNN's own argmax.

Pure numpy (no torch needed). Outputs ../public/models/gnn.json (weights + cached
layer-1 embeddings for inductive inference in the browser) and gnn_metrics.json.

Run after train.py:  python training/train_gnn.py
"""
import glob, json, sys
from pathlib import Path
import cv2, numpy as np, onnxruntime as ort

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "public" / "models"
CLASSES = ["Glioma", "Meningioma", "Normal", "Pituitary"]
K, HID, EPOCHS, LR, WD, SEED = 5, 64, 300, 0.01, 5e-4, 7

def nrm(a): return a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-9)

def features():
    lab = json.loads((OUT / "labels.json").read_text())
    mean, std = np.array(lab["mean"], np.float32), np.array(lab["std"], np.float32)
    sess = ort.InferenceSession(str(OUT / "brain-tumor-cnn.onnx"), providers=["CPUExecutionProvider"])
    LG, CAM, names, y = [], [], [], []
    for ci, c in enumerate(CLASSES):
        folder = next(p for p in ROOT.iterdir() if p.is_dir() and p.name.startswith("512") and c in p.name)
        for f in sorted(folder.rglob("*.jpg")):
            rgb = cv2.cvtColor(cv2.imread(str(f)), cv2.COLOR_BGR2RGB)
            s = cv2.resize(rgb, (128, 128), interpolation=cv2.INTER_AREA)
            x = ((s.astype(np.float32) / 255 - mean) / std).transpose(2, 0, 1)[None]
            lg, cam = sess.run(None, {"input": x.astype(np.float32)})
            LG.append(lg[0]); CAM.append(cam[0].ravel()); names.append(f.name); y.append(ci)
    return np.hstack([nrm(np.array(LG)), nrm(np.array(CAM))]).astype(np.float64), np.array(y), names

def knn_graph(X, k):
    S = X @ X.T; np.fill_diagonal(S, -9)
    idx = np.argsort(-S, 1)[:, :k]
    A = np.zeros((len(X), len(X)))
    for i, row in enumerate(idx): A[i, row] = 1
    A = np.maximum(A, A.T)
    return A / A.sum(1, keepdims=True), idx

def split(y, rng):
    tr, va, te = [], [], []
    for c in range(4):
        i = rng.permutation(np.where(y == c)[0]); n = len(i)
        te += i[: int(n * .2)].tolist(); va += i[int(n * .2): int(n * .4)].tolist(); tr += i[int(n * .4):].tolist()
    return np.array(tr), np.array(va), np.array(te)

def softmax(z): e = np.exp(z - z.max(1, keepdims=True)); return e / e.sum(1, keepdims=True)

class Adam:
    def __init__(s, shapes): s.m = [np.zeros(p) for p in shapes]; s.v = [np.zeros(p) for p in shapes]; s.t = 0
    def step(s, params, grads):
        s.t += 1
        for i, (p, g) in enumerate(zip(params, grads)):
            s.m[i] = .9 * s.m[i] + .1 * g; s.v[i] = .999 * s.v[i] + .001 * g * g
            p -= LR * (s.m[i] / (1 - .9 ** s.t)) / (np.sqrt(s.v[i] / (1 - .999 ** s.t)) + 1e-8)

def train(model, X, y, M, tr, va, rng):
    d = X.shape[1]; sc = lambda a, b: rng.normal(0, np.sqrt(2 / a), (a, b))
    if model == "sage": P = [sc(2 * d, HID), np.zeros(HID), sc(2 * HID, 4), np.zeros(4)]
    else: P = [sc(d, HID), np.zeros(HID), sc(HID, 4), np.zeros(4)]
    opt = Adam([p.shape for p in P]); Y = np.eye(4)[y]
    def fwd(P):
        if model == "sage":
            Z1 = np.hstack([X, M @ X]); H1 = np.maximum(Z1 @ P[0] + P[1], 0)
            Z2 = np.hstack([H1, M @ H1]); return Z1, H1, Z2, Z2 @ P[2] + P[3]
        Z1 = X; H1 = np.maximum(Z1 @ P[0] + P[1], 0); return Z1, H1, H1, H1 @ P[2] + P[3]
    best, bestP = -1, None
    for ep in range(EPOCHS):
        Z1, H1, Z2, O = fwd(P); G = np.zeros_like(O); pr = softmax(O)
        G[tr] = (pr[tr] - Y[tr]) / len(tr)
        gW2 = Z2.T @ G + WD * P[2]; gb2 = G.sum(0); gZ2 = G @ P[2].T
        if model == "sage":
            gH1 = gZ2[:, :HID] + M.T @ gZ2[:, HID:]
        else: gH1 = gZ2
        gH1 = gH1 * (H1 > 0)
        gW1 = Z1.T @ gH1 + WD * P[0]; gb1 = gH1.sum(0)
        opt.step(P, [gW1, gb1, gW2, gb2])
        v = (fwd(P)[3].argmax(1)[va] == y[va]).mean()
        if v > best: best, bestP = v, [p.copy() for p in P]
    return bestP, best, fwd

def main():
    rng = np.random.default_rng(SEED)
    X, y, names = features(); n = len(y)
    print(f"{n} nodes, feature dim {X.shape[1]}")
    M, idx = knn_graph(X, K)
    tr, va, te = split(y, rng)
    res = {}
    for model in ("sage", "mlp"):
        P, bv, fwd = train(model, X, y, M, tr, va, np.random.default_rng(SEED))
        pred = fwd(P)[3].argmax(1)
        res[model] = {"val": float(bv), "test": float((pred[te] == y[te]).mean())}
        if model == "sage": Psage, fwd_s = P, fwd
    # plain k-NN vote restricted to training nodes
    S = X @ X.T; S[:, ~np.isin(np.arange(n), tr)] = -9; np.fill_diagonal(S, -9)
    kn = np.argsort(-S, 1)[:, :K]
    kp = np.array([np.bincount(y[r], minlength=4).argmax() for r in kn])
    res["knn_vote"] = {"test": float((kp[te] == y[te]).mean())}
    res["cnn_argmax_on_same_nodes"] = {"test": float((X[:, :4].argmax(1)[te] == y[te]).mean())}
    Z1, H1, Z2, O = fwd_s(Psage)
    pred = O.argmax(1); cm = np.zeros((4, 4), int)
    for t, p in zip(y[te], pred[te]): cm[t, p] += 1
    res["sage_confusion_matrix"] = cm.tolist()
    res.update(nodes=n, k=K, hidden=HID, epochs=EPOCHS, split=[len(tr), len(va), len(te)], seed=SEED,
               caveat="Features come from a CNN that was trained on a different random split of the same images, so some test nodes were CNN-training images; treat as a prototype benchmark, not clinical evidence.")
    (ROOT / "training" / "gnn_metrics.json").write_text(json.dumps(res, indent=2))
    (OUT / "gnn.json").write_text(json.dumps({
        "k": K, "hidden": HID, "classes": CLASSES,
        "W1": np.round(Psage[0], 5).tolist(), "b1": np.round(Psage[1], 5).tolist(),
        "W2": np.round(Psage[2], 5).tolist(), "b2": np.round(Psage[3], 5).tolist(),
        "nodes": [{"f": names[i], "c": int(y[i]), "x": np.round(X[i], 4).tolist(), "h": np.round(H1[i], 3).tolist()} for i in range(n)],
    }, separators=(",", ":")))
    print(json.dumps({k: v for k, v in res.items() if k != "caveat"}, indent=1))

if __name__ == "__main__":
    sys.exit(main())
