import * as ort from 'onnxruntime-web/wasm'
import { getContext, loadImage, makeCanvas, turbo } from './imageProcessing'
import { CLASS_COLORS } from '../data/mockData'
import type { ClassificationResult, ClassScore, GradCamResult, TumorClass } from '../types'

const MODEL_URL = `${import.meta.env.BASE_URL}models/brain-tumor-cnn.onnx`
const LABELS_URL = `${import.meta.env.BASE_URL}models/labels.json`

interface ModelLabels {
  classes: TumorClass[]
  input_size: number
  mean: number[]
  std: number[]
}

let sessionPromise: Promise<ort.InferenceSession> | null = null
let modelBytes = 0

ort.env.wasm.wasmPaths = `${import.meta.env.BASE_URL}ort/`
ort.env.wasm.numThreads = 1
ort.env.wasm.proxy = false
ort.env.logLevel = 'error'

/**
 * Loads the ONNX classifier once and reuses it. onnxruntime-web needs a plain static
 * path for its wasm build, so those assets are copied into public/ort by
 * scripts/copy-ort-assets.mjs.
 */
function getSession(): Promise<ort.InferenceSession> {
  if (!sessionPromise) {
    sessionPromise = (async () => {
      const [labelsResponse, modelResponse] = await Promise.all([
        fetch(LABELS_URL),
        fetch(MODEL_URL),
      ])
      if (!labelsResponse.ok) throw new Error('models/labels.json could not be loaded.')
      if (!modelResponse.ok) throw new Error('models/brain-tumor-cnn.onnx could not be loaded.')

      const buffer = await modelResponse.arrayBuffer()
      modelBytes = buffer.byteLength

      const labels: ModelLabels = await labelsResponse.json()
      metadata = labels

      return ort.InferenceSession.create(buffer, {
        executionProviders: ['wasm'],
        graphOptimizationLevel: 'all',
      })
    })().catch((error) => {
      sessionPromise = null
      throw error
    })
  }
  return sessionPromise
}

let metadata: ModelLabels | null = null

function readLabels(): ModelLabels {
  if (!metadata) throw new Error('Model metadata was not loaded.')
  return metadata
}

function softmax(logits: ArrayLike<number>): number[] {
  let max = -Infinity
  for (let i = 0; i < logits.length; i += 1) max = Math.max(max, logits[i])
  const exps = Array.from({ length: logits.length }, (_, i) => Math.exp(logits[i] - max))
  const total = exps.reduce((sum, value) => sum + value, 0)
  return exps.map((value) => value / total)
}

/**
 * Draws the scan into the model's input grid, matching training preprocessing:
 * plain resize to 128x128 RGB (no augmentation), then ImageNet normalisation.
 */
function preprocess(
  img: HTMLImageElement,
  size: number,
  mean: number[],
  std: number[],
): { tensorData: Float32Array; grayscale: ImageData } {
  const canvas = makeCanvas(size, size)
  const ctx = getContext(canvas)
  ctx.imageSmoothingEnabled = true
  ctx.imageSmoothingQuality = 'high'
  ctx.drawImage(img, 0, 0, size, size)

  const imageData = ctx.getImageData(0, 0, size, size)
  const pixels = size * size
  const chw = new Float32Array(3 * pixels)

  for (let p = 0; p < pixels; p += 1) {
    const i = p * 4
    chw[p] = (imageData.data[i] / 255 - mean[0]) / std[0]
    chw[p + pixels] = (imageData.data[i + 1] / 255 - mean[1]) / std[1]
    chw[p + 2 * pixels] = (imageData.data[i + 2] / 255 - mean[2]) / std[2]
  }

  return { tensorData: chw, grayscale: imageData }
}

/** Bilinear upsample of the CAM grid to the input resolution. */
function upsample(cam: Float32Array, gridSize: number, outSize: number): Float32Array {
  const out = new Float32Array(outSize * outSize)
  const scale = gridSize / outSize

  for (let y = 0; y < outSize; y += 1) {
    const gy = Math.min(gridSize - 1, Math.max(0, (y + 0.5) * scale - 0.5))
    const y0 = Math.floor(gy)
    const y1 = Math.min(gridSize - 1, y0 + 1)
    const fy = gy - y0

    for (let x = 0; x < outSize; x += 1) {
      const gx = Math.min(gridSize - 1, Math.max(0, (x + 0.5) * scale - 0.5))
      const x0 = Math.floor(gx)
      const x1 = Math.min(gridSize - 1, x0 + 1)
      const fx = gx - x0

      const top = cam[y0 * gridSize + x0] * (1 - fx) + cam[y0 * gridSize + x1] * fx
      const bottom = cam[y1 * gridSize + x0] * (1 - fx) + cam[y1 * gridSize + x1] * fx
      out[y * outSize + x] = top * (1 - fy) + bottom * fy
    }
  }
  return out
}

/**
 * Paints the turbo-coloured CAM over the greyscale scan, with a crosshair on the
 * strongest cell. ReLU is already applied inside the exported graph.
 */
function renderGradCam(
  grayscale: ImageData,
  cam: Float32Array,
  size: number,
  gridSize: number,
  label: TumorClass,
): GradCamResult {
  let maxValue = 0
  let peakIndex = 0
  for (let p = 0; p < cam.length; p += 1) {
    if (cam[p] > maxValue) {
      maxValue = cam[p]
      peakIndex = p
    }
  }

  const canvas = makeCanvas(size, size)
  const ctx = getContext(canvas)
  const output = ctx.createImageData(size, size)

  for (let p = 0; p < size * size; p += 1) {
    const intensity = grayscale.data[p * 4]
    const [r, g, b] = turbo(maxValue > 0 ? cam[p] / maxValue : 0)
    // Blend 45% heatmap over the desaturated scan so anatomy stays readable.
    output.data[p * 4] = intensity * 0.55 + r * 0.45
    output.data[p * 4 + 1] = intensity * 0.55 + g * 0.45
    output.data[p * 4 + 2] = intensity * 0.55 + b * 0.45
    output.data[p * 4 + 3] = 255
  }
  ctx.putImageData(output, 0, 0)

  const peakX = peakIndex % size
  const peakY = (peakIndex / size) | 0
  ctx.strokeStyle = CLASS_COLORS[label]
  ctx.lineWidth = 1.5
  ctx.beginPath()
  ctx.arc(peakX, peakY, 8, 0, Math.PI * 2)
  ctx.moveTo(peakX - 14, peakY)
  ctx.lineTo(peakX - 5, peakY)
  ctx.moveTo(peakX + 5, peakY)
  ctx.lineTo(peakX + 14, peakY)
  ctx.moveTo(peakX, peakY - 14)
  ctx.lineTo(peakX, peakY - 5)
  ctx.moveTo(peakX, peakY + 5)
  ctx.lineTo(peakX, peakY + 14)
  ctx.stroke()

  return {
    dataUrl: canvas.toDataURL('image/png'),
    peak: { x: peakX, y: peakY },
    gridSize,
  }
}

function unit(v: ArrayLike<number>): number[] {
  let s = 0
  for (let i = 0; i < v.length; i += 1) s += v[i] * v[i]
  const n = Math.sqrt(s) + 1e-9
  return Array.from({ length: v.length }, (_, i) => v[i] / n)
}

/** Runs the real trained classifier over an uploaded scan. */
export async function classifyScan(dataUrl: string): Promise<ClassificationResult> {
  const [session, img] = await Promise.all([getSession(), loadImage(dataUrl)])
  const labels = readLabels()
  const size = labels.input_size

  const { tensorData, grayscale } = preprocess(img, size, labels.mean, labels.std)
  const input = new ort.Tensor('float32', tensorData, [1, 3, size, size])

  const started = performance.now()
  const output = await session.run({ [session.inputNames[0]]: input })
  const inferenceMs = performance.now() - started

  const logits = output[session.outputNames[0]].data as Float32Array
  const camTensor = output.gradcam as ort.Tensor
  const camData = camTensor.data as Float32Array
  const [, , camH, camW] = camTensor.dims

  const scores: ClassScore[] = softmax(logits)
    .map((probability, index) => ({ label: labels.classes[index], probability }))
    .sort((a, b) => b.probability - a.probability)

  const topIndex = labels.classes.indexOf(scores[0].label)
  const topCam = camData.slice(topIndex * camH * camW, (topIndex + 1) * camH * camW)
  const gradcam = renderGradCam(grayscale, upsample(topCam, camH, size), size, camH, scores[0].label)

  return {
    scores,
    topLabel: scores[0].label,
    topProbability: scores[0].probability,
    gradcam,
    inputSize: size,
    inferenceMs,
    modelBytes,
    // Same feature definition as training/train_gnn.py: unit(logits) ++ unit(all CAM maps).
    features: [...unit(logits), ...unit(camData)],
    method:
      'True Grad-CAM: the network ends in global average pooling, so the CAM channel weights ' +
      'collapse to the classifier weights and the map is computed inside the ONNX graph.',
  }
}
