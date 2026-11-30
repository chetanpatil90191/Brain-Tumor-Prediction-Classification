# Neuro-Oncology AI Diagnostic Suite

A browser-based research prototype for brain-MRI triage. A CNN classifies a slice as
Glioma, Meningioma, Normal or Pituitary; Grad-CAM shows where the network looked; a
classical image-processing step proposes a lesion mask; and a GraphSAGE model compares
the scan with similar dataset cases. **Everything runs client-side. Not for clinical use.**

## Workflow

1. **Patient Intake & MRI Upload** - scan, demographics, symptoms, labs, PDF/DOCX/TXT documents.
2. **Segmentation & CNN Vision** - original, lesion mask, Grad-CAM, class probabilities, held-out metrics.
3. **GNN Patient Network** - k nearest dataset cases and a GraphSAGE prediction.
4. **Research Report** - findings, CNN/GraphSAGE agreement, passages retrieved from uploaded documents, printable.

## Quick start

```bash
npm install
npm run dev          # http://localhost:5173
npm run build        # type-check, bundle, then verify the ONNX asset
```

## What is real, what is heuristic, what is static

| Component | Status | Where |
|---|---|---|
| 4-class CNN (1,138,148 params, 91.9% held-out test accuracy) | **Trained** (PyTorch), exported to ONNX, run in-browser | `training/train.py`, `src/lib/classifier.ts` |
| Grad-CAM | **Real**, computed inside the ONNX graph | `training/train.py` (`ExportModel`) |
| GraphSAGE patient-similarity model (95.7% test accuracy on held-out nodes) | **Trained** (numpy), inductive inference in-browser | `training/train_gnn.py`, `src/lib/gnn.ts` |
| Lesion mask | **Classical heuristic** (skull-stripped two-stage Otsu), *not* a U-Net; no pixel labels exist to train or score one | `src/lib/imageProcessing.ts` |
| Uploaded-document RAG | **Client-side lexical retrieval** by predicted tumor class, followed by an extractive report with document citations; no LLM is used | `src/lib/documents.ts`, `src/lib/rag.ts`, `src/components/steps/Step4RAGReport.tsx` |
| "Demo records" in Step 1 | **Synthetic placeholders** with no scans | `src/data/mockData.ts` |

Known limitations: the dataset has no patient identifiers, so the random stratified split
may place slices of one patient in both train and test, which can inflate accuracy. The GNN
features come from a CNN that saw most of the same images, so its benchmark is a prototype
figure, not clinical evidence (see `training/gnn_metrics.json`).

## Retraining

```bash
# dataset folders (512Glioma-*, 512Meningioma-*, ...) sit next to package.json
python training/inspect_data.py        # dataset sanity check + montage
python training/train.py               # CNN -> public/models/brain-tumor-cnn.onnx, metrics.json
python training/train_gnn.py           # GraphSAGE -> public/models/gnn.json, gnn_metrics.json
```

## Tests

```bash
npm run test:parity   # Python ONNX vs browser-style pre-processing (needs dataset)
npm run test:gnn      # TypeScript GraphSAGE vs numpy reference (python training/gnn_reference.py first)
npm run test:seg      # TypeScript lesion mask vs OpenCV reference (python training/seg_reference.py first)
npm run test:e2e      # Playwright walk-through of all four steps (needs `npm run build` + preview)
```

## Tech stack

React 18, TypeScript, Vite, Tailwind CSS, ONNX Runtime Web (WASM), pdfjs-dist, mammoth,
lucide-react. `recharts` and `react-force-graph-2d` are no longer imported and can be
removed with `npm uninstall`.
