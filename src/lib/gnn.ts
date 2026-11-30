/**
 * Inductive GraphSAGE inference in the browser. Pure functions, no DOM, so the maths can
 * be unit-tested in Node (see scripts/gnn-check.mjs).
 *
 * training/train_gnn.py exports the weights plus every dataset node's feature vector and
 * cached layer-1 embedding. A new scan is attached to its k most similar dataset nodes
 * (cosine), then:  h1 = relu([x, mean(neighbour x)] W1 + b1)
 *                  out = [h1, mean(neighbour h1)] W2 + b2
 */
import type { GnnResult, TumorClass } from '../types'

export interface GnnNode { f: string; c: number; x: number[]; h: number[] }
export interface GnnModel {
  k: number
  hidden: number
  classes: TumorClass[]
  W1: number[][]
  b1: number[]
  W2: number[][]
  b2: number[]
  nodes: GnnNode[]
}

const GNN_URL = `${import.meta.env.BASE_URL}models/gnn.json`
let modelPromise: Promise<GnnModel | null> | null = null

export function loadGnn(): Promise<GnnModel | null> {
  if (!modelPromise) {
    modelPromise = fetch(GNN_URL)
      .then((r) => (r.ok ? (r.json() as Promise<GnnModel>) : null))
      .catch(() => null)
  }
  return modelPromise
}

function norm(v: number[]): number {
  let s = 0
  for (const a of v) s += a * a
  return Math.sqrt(s) + 1e-9
}

function vecMat(v: number[], W: number[][], b: number[]): number[] {
  const out = b.slice()
  for (let i = 0; i < v.length; i += 1) {
    const vi = v[i]
    if (vi === 0) continue
    const row = W[i]
    for (let j = 0; j < out.length; j += 1) out[j] += vi * row[j]
  }
  return out
}

function mean(rows: number[][]): number[] {
  const out = new Array<number>(rows[0].length).fill(0)
  for (const r of rows) for (let j = 0; j < out.length; j += 1) out[j] += r[j] / rows.length
  return out
}

export function runGnn(model: GnnModel, features: number[]): GnnResult {
  const qn = norm(features)
  const sims = model.nodes.map((n, i) => {
    let dot = 0
    for (let j = 0; j < features.length; j += 1) dot += features[j] * n.x[j]
    return { i, sim: dot / (qn * norm(n.x)) }
  })
  sims.sort((a, b) => b.sim - a.sim)
  const top = sims.slice(0, model.k)
  const nbrs = top.map((t) => model.nodes[t.i])

  const h1 = vecMat([...features, ...mean(nbrs.map((n) => n.x))], model.W1, model.b1).map((v) => Math.max(0, v))
  const logits = vecMat([...h1, ...mean(nbrs.map((n) => n.h))], model.W2, model.b2)

  let max = -Infinity
  for (const l of logits) max = Math.max(max, l)
  const exps = logits.map((l) => Math.exp(l - max))
  const total = exps.reduce((a, b) => a + b, 0)
  const probs = exps.map((e) => e / total)
  const best = probs.indexOf(Math.max(...probs))

  return {
    label: model.classes[best],
    probability: probs[best],
    probabilities: model.classes.map((label, i) => ({ label, probability: probs[i] })),
    neighbours: top.map((t) => ({
      file: model.nodes[t.i].f,
      label: model.classes[model.nodes[t.i].c],
      similarity: t.sim,
    })),
  }
}
