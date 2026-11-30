import type { BoundingBox, SegmentationResult, VisionAnalysis } from '../types'

export const ANALYSIS_SIZE = 224

let idCounter = 0
export function createId(prefix: string): string {
  idCounter += 1
  return `${prefix}-${Date.now().toString(36)}-${idCounter}`
}

export function loadImage(src: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image()
    img.onload = () => resolve(img)
    img.onerror = () => reject(new Error('The file could not be decoded as an image.'))
    img.src = src
  })
}

export function fileToDataUrl(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader()
    reader.onload = () => resolve(reader.result as string)
    reader.onerror = () => reject(new Error('The file could not be read from disk.'))
    reader.readAsDataURL(file)
  })
}

export function makeCanvas(width: number, height: number): HTMLCanvasElement {
  const canvas = document.createElement('canvas')
  canvas.width = width
  canvas.height = height
  return canvas
}

export function getContext(canvas: HTMLCanvasElement): CanvasRenderingContext2D {
  const ctx = canvas.getContext('2d', { willReadFrequently: true })
  if (!ctx) throw new Error('Canvas 2D context is unavailable in this browser.')
  return ctx
}

/**
 * Draws the source image into a square ANALYSIS_SIZE canvas, letterboxed on black
 * so anatomy is never stretched, then converts to 8-bit luminance.
 */
function toGrayscale(img: HTMLImageElement) {
  const size = ANALYSIS_SIZE
  const canvas = makeCanvas(size, size)
  const ctx = getContext(canvas)
  ctx.fillStyle = '#000000'
  ctx.fillRect(0, 0, size, size)

  const srcW = img.naturalWidth || img.width
  const srcH = img.naturalHeight || img.height
  const scale = size / Math.max(srcW, srcH)
  const drawW = Math.max(1, Math.round(srcW * scale))
  const drawH = Math.max(1, Math.round(srcH * scale))
  ctx.drawImage(img, (size - drawW) / 2, (size - drawH) / 2, drawW, drawH)

  const rgba = ctx.getImageData(0, 0, size, size).data
  const gray = new Uint8ClampedArray(size * size)
  for (let p = 0, i = 0; p < gray.length; p += 1, i += 4) {
    gray[p] = (rgba[i] * 0.299 + rgba[i + 1] * 0.587 + rgba[i + 2] * 0.114) | 0
  }
  return { gray, width: size, height: size, canvas }
}

function buildHistogram(gray: Uint8ClampedArray, mask?: Uint8Array): Uint32Array {
  const hist = new Uint32Array(256)
  for (let p = 0; p < gray.length; p += 1) {
    if (mask && mask[p] === 0) continue
    hist[gray[p]] += 1
  }
  return hist
}

/** Otsu's method: the threshold maximising between-class variance. */
function otsuThreshold(hist: Uint32Array): number {
  let total = 0
  let weightedSum = 0
  for (let i = 0; i < 256; i += 1) {
    total += hist[i]
    weightedSum += i * hist[i]
  }
  if (total === 0) return 127

  let sumBackground = 0
  let weightBackground = 0
  let bestVariance = -1
  let bestThreshold = 127

  for (let t = 0; t < 256; t += 1) {
    weightBackground += hist[t]
    if (weightBackground === 0) continue
    const weightForeground = total - weightBackground
    if (weightForeground === 0) break

    sumBackground += t * hist[t]
    const meanBackground = sumBackground / weightBackground
    const meanForeground = (weightedSum - sumBackground) / weightForeground
    const between = weightBackground * weightForeground * (meanBackground - meanForeground) ** 2

    if (between > bestVariance) {
      bestVariance = between
      bestThreshold = t
    }
  }
  return bestThreshold
}

interface ComponentResult {
  labels: Int32Array
  sizes: number[]
  bestLabel: number
}

function labelComponents(mask: Uint8Array, width: number, height: number): ComponentResult {
  const labels = new Int32Array(width * height).fill(-1)
  const stack = new Int32Array(width * height)
  const sizes: number[] = []
  let current = 0
  let bestLabel = -1
  let bestSize = 0

  for (let start = 0; start < mask.length; start += 1) {
    if (mask[start] === 0 || labels[start] !== -1) continue

    let pointer = 0
    stack[pointer] = start
    pointer += 1
    labels[start] = current
    let size = 0

    while (pointer > 0) {
      pointer -= 1
      const p = stack[pointer]
      size += 1
      const x = p % width
      const y = (p / width) | 0

      for (let dy = -1; dy <= 1; dy += 1) {
        for (let dx = -1; dx <= 1; dx += 1) {
          if (dx === 0 && dy === 0) continue
          const nx = x + dx
          const ny = y + dy
          if (nx < 0 || ny < 0 || nx >= width || ny >= height) continue
          const np = ny * width + nx
          if (mask[np] === 1 && labels[np] === -1) {
            labels[np] = current
            stack[pointer] = np
            pointer += 1
          }
        }
      }
    }

    sizes[current] = size
    if (size > bestSize) {
      bestSize = size
      bestLabel = current
    }
    current += 1
  }

  return { labels, sizes, bestLabel }
}

function componentToMask(result: ComponentResult, width: number, height: number, label: number): Uint8Array {
  const mask = new Uint8Array(width * height)
  if (label < 0) return mask
  for (let p = 0; p < mask.length; p += 1) {
    if (result.labels[p] === label) mask[p] = 1
  }
  return mask
}

/** Separable morphological pass, used to fill interior holes in the lesion mask. */
function morph(mask: Uint8Array, width: number, height: number, radius: number, dilate: boolean): Uint8Array {
  const pick = dilate ? Math.max : Math.min
  const edge = dilate ? 0 : 1

  const horizontal = new Uint8Array(width * height)
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      let value = edge
      for (let d = -radius; d <= radius; d += 1) {
        const nx = Math.min(width - 1, Math.max(0, x + d))
        value = pick(value, mask[y * width + nx])
      }
      horizontal[y * width + x] = value
    }
  }

  const output = new Uint8Array(width * height)
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      let value = edge
      for (let d = -radius; d <= radius; d += 1) {
        const ny = Math.min(height - 1, Math.max(0, y + d))
        value = pick(value, horizontal[ny * width + x])
      }
      output[y * width + x] = value
    }
  }
  return output
}


const TURBO_STOPS: Array<[number, number, number, number]> = [
  [0.0, 48, 18, 59],
  [0.125, 70, 107, 227],
  [0.25, 54, 166, 244],
  [0.375, 30, 214, 214],
  [0.5, 70, 248, 132],
  [0.625, 175, 240, 91],
  [0.75, 254, 212, 49],
  [0.875, 239, 124, 30],
  [1.0, 180, 4, 38],
]

export function turbo(t: number): [number, number, number] {
  const clamped = Math.min(1, Math.max(0, t))
  for (let i = 0; i < TURBO_STOPS.length - 1; i += 1) {
    const [p0, r0, g0, b0] = TURBO_STOPS[i]
    const [p1, r1, g1, b1] = TURBO_STOPS[i + 1]
    if (clamped >= p0 && clamped <= p1) {
      const span = p1 - p0
      const f = span === 0 ? 0 : (clamped - p0) / span
      return [
        Math.round(r0 + (r1 - r0) * f),
        Math.round(g0 + (g1 - g0) * f),
        Math.round(b0 + (b1 - b0) * f),
      ]
    }
  }
  const last = TURBO_STOPS[TURBO_STOPS.length - 1]
  return [last[1], last[2], last[3]]
}

function computeBoundingBox(mask: Uint8Array, width: number, height: number): BoundingBox | null {
  let minX = width
  let minY = height
  let maxX = -1
  let maxY = -1

  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      if (mask[y * width + x] === 0) continue
      if (x < minX) minX = x
      if (x > maxX) maxX = x
      if (y < minY) minY = y
      if (y > maxY) maxY = y
    }
  }
  if (maxX < 0) return null
  return { x: minX, y: minY, w: maxX - minX + 1, h: maxY - minY + 1 }
}

/** Morphology with a disk structuring element; out-of-frame neighbours are ignored (neutral border). */
function diskMorph(mask: Uint8Array, width: number, height: number, radius: number, dilate: boolean): Uint8Array {
  const offsets: Array<[number, number]> = []
  for (let dy = -radius; dy <= radius; dy += 1) {
    for (let dx = -radius; dx <= radius; dx += 1) {
      if (dx * dx + dy * dy <= radius * radius) offsets.push([dx, dy])
    }
  }
  const out = new Uint8Array(width * height)
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      let value = dilate ? 0 : 1
      for (const [dx, dy] of offsets) {
        const nx = x + dx
        const ny = y + dy
        if (nx < 0 || ny < 0 || nx >= width || ny >= height) continue
        const v = mask[ny * width + nx]
        if (dilate ? v === 1 : v === 0) {
          value = dilate ? 1 : 0
          break
        }
      }
      out[y * width + x] = value
    }
  }
  return out
}

/** Fills interior holes: background not reachable from the frame border becomes foreground. */
function fillHoles(mask: Uint8Array, width: number, height: number): Uint8Array {
  const outside = new Uint8Array(width * height)
  const stack: number[] = []
  const push = (x: number, y: number) => {
    const p = y * width + x
    if (mask[p] === 0 && outside[p] === 0) {
      outside[p] = 1
      stack.push(p)
    }
  }
  for (let x = 0; x < width; x += 1) {
    push(x, 0)
    push(x, height - 1)
  }
  for (let y = 0; y < height; y += 1) {
    push(0, y)
    push(width - 1, y)
  }
  while (stack.length > 0) {
    const p = stack.pop() as number
    const x = p % width
    const y = (p / width) | 0
    if (x > 0) push(x - 1, y)
    if (x < width - 1) push(x + 1, y)
    if (y > 0) push(x, y - 1)
    if (y < height - 1) push(x, y + 1)
  }
  const filled = new Uint8Array(width * height)
  for (let p = 0; p < filled.length; p += 1) filled[p] = outside[p] === 1 ? 0 : 1
  return filled
}

/** Share of the frame the eroded "brain" region must keep, otherwise erosion is undone. */
const MIN_BRAIN_FRACTION = 0.02
/** Erosion radius as a fraction of the head's equivalent radius (about 3 x 0.05). */
export const ERODE_FRACTION = 0.15

/**
 * Skull-stripped two-stage lesion segmentation:
 *   1. Otsu over the whole slice, keep the largest blob, close it and fill holes => head.
 *   2. Erode the head inward (disk, ~15% of its radius) to discard scalp, skull and
 *      meningeal rim => brain region.
 *   3. Otsu re-computed inside the brain region; keep the largest bright component
 *      that is neither speckle nor most of the brain; light closing.
 * Without step 2 the largest bright component is almost always the scalp/skull ring
 * (see Chapter 5, section 5.7). This is classical image processing, NOT a trained U-Net.
 */
export function segmentLesion(gray: Uint8ClampedArray | Uint8Array, width: number, height: number) {
  const totalPixels = width * height
  const headThreshold = otsuThreshold(buildHistogram(gray as Uint8ClampedArray))

  let head = new Uint8Array(totalPixels)
  for (let p = 0; p < totalPixels; p += 1) if (gray[p] > headThreshold) head[p] = 1

  const headComponents = labelComponents(head, width, height)
  const headBlob = headComponents.bestLabel >= 0 ? headComponents.sizes[headComponents.bestLabel] : 0
  if (headBlob > totalPixels * 0.85 || headBlob < totalPixels * 0.02) {
    head = new Uint8Array(totalPixels).fill(1)
  } else {
    head = componentToMask(headComponents, width, height, headComponents.bestLabel)
  }
  head = fillHoles(diskMorph(diskMorph(head, width, height, 5, true), width, height, 5, false), width, height)

  let headPixels = 0
  for (let p = 0; p < totalPixels; p += 1) headPixels += head[p]

  const radius = Math.max(2, Math.round(Math.sqrt(Math.max(headPixels, 1) / Math.PI) * ERODE_FRACTION))
  let brain = diskMorph(head, width, height, radius, false)
  let brainPixels = 0
  for (let p = 0; p < totalPixels; p += 1) brainPixels += brain[p]
  if (brainPixels < totalPixels * MIN_BRAIN_FRACTION) {
    brain = head
    brainPixels = headPixels
  }

  const innerThreshold = otsuThreshold(buildHistogram(gray as Uint8ClampedArray, brain))
  const candidate = new Uint8Array(totalPixels)
  for (let p = 0; p < totalPixels; p += 1) if (brain[p] === 1 && gray[p] > innerThreshold) candidate[p] = 1

  const components = labelComponents(candidate, width, height)
  let chosenLabel = -1
  let chosenSize = 0
  for (let label = 0; label < components.sizes.length; label += 1) {
    const size = components.sizes[label]
    if (size > brainPixels * 0.4 || size < totalPixels * 0.0015) continue
    if (size > chosenSize) {
      chosenSize = size
      chosenLabel = label
    }
  }

  let mask = componentToMask(components, width, height, chosenLabel)
  if (chosenLabel >= 0) {
    mask = morph(mask, width, height, 2, true)
    mask = morph(mask, width, height, 2, false)
  }

  return { mask, headMask: brain, headPixels, threshold: innerThreshold }
}

function renderSegmentationOverlay(
  base: HTMLCanvasElement,
  mask: Uint8Array,
  width: number,
  height: number,
): string {
  const canvas = makeCanvas(width, height)
  const ctx = getContext(canvas)
  ctx.drawImage(base, 0, 0)

  const overlay = ctx.getImageData(0, 0, width, height)
  const data = overlay.data
  const totalPixels = width * height

  for (let p = 0; p < totalPixels; p += 1) {
    if (mask[p] === 0) continue
    const i = p * 4
    data[i] = Math.round(data[i] * 0.45 + 34 * 0.55)
    data[i + 1] = Math.round(data[i + 1] * 0.45 + 211 * 0.55)
    data[i + 2] = Math.round(data[i + 2] * 0.45 + 238 * 0.55)
  }
  ctx.putImageData(overlay, 0, 0)

  ctx.strokeStyle = 'rgba(34, 211, 238, 0.95)'
  ctx.lineWidth = 1
  ctx.beginPath()
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      if (mask[y * width + x] === 0) continue
      const edge =
        x === 0 ||
        y === 0 ||
        x === width - 1 ||
        y === height - 1 ||
        mask[y * width + x - 1] === 0 ||
        mask[y * width + x + 1] === 0 ||
        mask[(y - 1) * width + x] === 0 ||
        mask[(y + 1) * width + x] === 0
      if (!edge) continue
      ctx.moveTo(x + 0.5, y + 0.5)
      ctx.lineTo(x + 1.5, y + 0.5)
      ctx.lineTo(x + 1.5, y + 1.5)
      ctx.lineTo(x + 0.5, y + 1.5)
      ctx.closePath()
    }
  }
  ctx.stroke()

  return canvas.toDataURL('image/png')
}

export async function analyzeScan(dataUrl: string): Promise<VisionAnalysis> {
  const img = await loadImage(dataUrl)
  const { gray, width, height, canvas } = toGrayscale(img)
  const { mask, headPixels, threshold } = segmentLesion(gray, width, height)

  const totalPixels = width * height
  let lesionPixels = 0
  let intensitySum = 0
  for (let p = 0; p < totalPixels; p += 1) {
    if (mask[p] === 0) continue
    lesionPixels += 1
    intensitySum += gray[p]
  }

  const segmentation: SegmentationResult = {
    dataUrl: renderSegmentationOverlay(canvas, mask, width, height),
    lesionPixels,
    lesionAreaPercent: Number(((lesionPixels / totalPixels) * 100).toFixed(2)),
    headAreaPercent: Number(((headPixels / totalPixels) * 100).toFixed(2)),
    meanLesionIntensity:
      lesionPixels > 0 ? Number((intensitySum / lesionPixels).toFixed(1)) : 0,
    boundingBox: computeBoundingBox(mask, width, height),
    method: `Skull-stripped two-stage Otsu (inner threshold ${threshold}) + morphological closing`,
  }

  return {
    originalDataUrl: canvas.toDataURL('image/png'),
    width,
    height,
    segmentation,
    computedAt: Date.now(),
  }
}

/**
 * Draws a synthetic axial brain slice so the demo path still exercises the real
 * analysis pipeline (this is generated artwork, not patient data).
 */
export function createSampleScanDataUrl(): string {
  const size = 512
  const canvas = makeCanvas(size, size)
  const ctx = getContext(canvas)
  const cx = size / 2
  const cy = size / 2

  ctx.fillStyle = '#000000'
  ctx.fillRect(0, 0, size, size)

  const skull = ctx.createRadialGradient(cx, cy, 40, cx, cy, 250)
  skull.addColorStop(0, '#3a3a3a')
  skull.addColorStop(0.72, '#8a8a8a')
  skull.addColorStop(1, '#141414')
  ctx.fillStyle = skull
  ctx.beginPath()
  ctx.ellipse(cx, cy, 244, 252, 0, 0, Math.PI * 2)
  ctx.fill()

  const brain = ctx.createRadialGradient(cx - 20, cy - 15, 20, cx, cy, 215)
  brain.addColorStop(0, '#b4b4b4')
  brain.addColorStop(0.65, '#7d7d7d')
  brain.addColorStop(1, '#4a4a4a')
  ctx.fillStyle = brain
  ctx.beginPath()
  ctx.ellipse(cx, cy, 212, 220, 0, 0, Math.PI * 2)
  ctx.fill()

  ctx.fillStyle = '#1c1c1c'
  ctx.beginPath()
  ctx.ellipse(cx - 34, cy - 12, 22, 34, 0.25, 0, Math.PI * 2)
  ctx.ellipse(cx + 34, cy - 12, 22, 34, -0.25, 0, Math.PI * 2)
  ctx.fill()

  ctx.strokeStyle = 'rgba(40, 40, 40, 0.55)'
  ctx.lineWidth = 3
  for (let i = 0; i < 7; i += 1) {
    ctx.beginPath()
    ctx.ellipse(cx, cy, 60 + i * 22, 66 + i * 23, 0, Math.PI * 0.08, Math.PI * 0.92)
    ctx.stroke()
  }

  const lesionX = cx + 58
  const lesionY = cy - 34
  ctx.fillStyle = '#f2f2f2'
  ctx.beginPath()
  for (let a = 0; a <= Math.PI * 2 + 0.01; a += Math.PI / 18) {
    const wobble = 1 + 0.18 * Math.sin(a * 3) + 0.09 * Math.cos(a * 5)
    const rx = 62 * wobble
    const ry = 70 * wobble
    const x = lesionX + Math.cos(a) * rx
    const y = lesionY + Math.sin(a) * ry
    if (a === 0) ctx.moveTo(x, y)
    else ctx.lineTo(x, y)
  }
  ctx.closePath()
  ctx.fill()

  ctx.fillStyle = 'rgba(255, 255, 255, 0.55)'
  ctx.beginPath()
  ctx.ellipse(lesionX - 16, lesionY - 20, 22, 18, 0.4, 0, Math.PI * 2)
  ctx.fill()

  return canvas.toDataURL('image/png')
}
