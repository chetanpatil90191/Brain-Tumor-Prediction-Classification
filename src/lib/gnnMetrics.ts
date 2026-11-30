const URL_ = `${import.meta.env.BASE_URL}models/gnn_metrics.json`

export interface GnnMetrics {
  sage: { val: number; test: number }
  mlp: { val: number; test: number }
  knn_vote: { test: number }
  cnn_argmax_on_same_nodes: { test: number }
  sage_confusion_matrix: number[][]
  nodes: number
  k: number
  hidden: number
  epochs: number
  split: number[]
  caveat: string
}

let p: Promise<GnnMetrics | null> | null = null
/** Benchmark written by training/train_gnn.py. Kept free of heavy imports. */
export function loadGnnMetrics(): Promise<GnnMetrics | null> {
  if (!p) p = fetch(URL_).then((r) => (r.ok ? (r.json() as Promise<GnnMetrics>) : null)).catch(() => null)
  return p
}
