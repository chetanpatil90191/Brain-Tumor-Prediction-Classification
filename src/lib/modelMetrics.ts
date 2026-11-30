import type { TumorClass } from '../types'

const METRICS_URL = `${import.meta.env.BASE_URL}models/metrics.json`

export interface ModelMetrics {
  test_accuracy: number
  val_accuracy: number
  best_epoch: number
  parameters: number
  per_class: Record<TumorClass, { accuracy: number; support: number }>
  confusion_matrix: number[][]
}

let metricsPromise: Promise<ModelMetrics | null> | null = null

/**
 * Held-out performance measured by training/train.py, read from metrics.json.
 * Deliberately in its own module: the UI imports this on mount, and keeping it
 * free of the onnxruntime import stops the 850 KB runtime landing in the
 * entry chunk.
 */
export function loadModelMetrics(): Promise<ModelMetrics | null> {
  if (!metricsPromise) {
    metricsPromise = fetch(METRICS_URL)
      .then((response) => (response.ok ? (response.json() as Promise<ModelMetrics>) : null))
      .catch(() => null)
  }
  return metricsPromise
}
