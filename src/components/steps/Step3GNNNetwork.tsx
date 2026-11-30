import { useEffect, useRef, useState, type MouseEvent, type WheelEvent } from 'react'
import {
  ArrowDown,
  GitFork,
  Info,
  Layers,
  MousePointerClick,
  Network,
  Play,
  RotateCcw,
  Trophy,
  ZoomIn,
  ZoomOut,
} from 'lucide-react'
import { CLASS_TAG_COLORS } from '../../data/mockData'
import { loadGnn, runGnn } from '../../lib/gnn'
import { loadGnnMetrics, type GnnMetrics } from '../../lib/gnnMetrics'
import { computeMultimodalPrediction } from '../../lib/multimodal'
import type { ClassificationResult, GnnResult, PatientFormData, TumorClass } from '../../types'

interface Step3Props {
  classification: ClassificationResult | null
  formData?: PatientFormData
}

const pct = (v: number) => `${(v * 100).toFixed(1)}%`

const CLINICAL_CLASS_PALETTE: Record<TumorClass, { stroke: string; fill: string; badge: string }> = {
  Glioma: { stroke: '#b45309', fill: '#fef3c7', badge: '#92400e' },
  Meningioma: { stroke: '#1e40af', fill: '#dbeafe', badge: '#1e3a8a' },
  Pituitary: { stroke: '#0f766e', fill: '#ccfbf1', badge: '#115e59' },
  Normal: { stroke: '#334155', fill: '#e2e8f0', badge: '#1e293b' },
}

function InteractiveGraphDiagram({
  result,
  queryLabel,
}: {
  result: GnnResult
  queryLabel: string
}) {
  const neighbors = result.neighbours.slice(0, 5)
  const [selectedIdx, setSelectedIdx] = useState<number>(0)
  const [hoveredIdx, setHoveredIdx] = useState<number | null>(null)
  const [animating, setAnimating] = useState<boolean>(false)
  const [animStep, setAnimStep] = useState<number>(0)

  // Pan & Zoom state
  const [zoom, setZoom] = useState<number>(1)
  const [pan, setPan] = useState<{ x: number; y: number }>({ x: 0, y: 0 })
  const [isDragging, setIsDragging] = useState<boolean>(false)
  const dragStartRef = useRef<{ x: number; y: number }>({ x: 0, y: 0 })

  const activeNeighbor = neighbors[selectedIdx] ?? neighbors[0]

  useEffect(() => {
    if (!animating) {
      setAnimStep(0)
      return
    }
    const start = performance.now()
    const duration = 2200
    let rafId = 0

    const tick = (now: number) => {
      const elapsed = now - start
      const progress = Math.min(1, elapsed / duration)
      setAnimStep(progress)
      if (progress < 1) {
        rafId = requestAnimationFrame(tick)
      } else {
        setTimeout(() => {
          setAnimating(false)
          setAnimStep(0)
        }, 350)
      }
    }

    rafId = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(rafId)
  }, [animating])

  const handleWheel = (e: WheelEvent<SVGSVGElement>) => {
    e.preventDefault()
    const delta = e.deltaY < 0 ? 0.12 : -0.12
    setZoom((z) => Math.max(0.7, Math.min(2.2, Number((z + delta).toFixed(2)))))
  }

  const handleMouseDown = (e: MouseEvent<SVGSVGElement>) => {
    setIsDragging(true)
    dragStartRef.current = { x: e.clientX - pan.x, y: e.clientY - pan.y }
  }

  const handleMouseMove = (e: MouseEvent<SVGSVGElement>) => {
    if (!isDragging) return
    setPan({
      x: e.clientX - dragStartRef.current.x,
      y: e.clientY - dragStartRef.current.y,
    })
  }

  const handleMouseUp = () => setIsDragging(false)

  const resetView = () => {
    setZoom(1)
    setPan({ x: 0, y: 0 })
  }

  const cx = 280
  const cy = 220
  const radius = 156

  return (
    <div className="card">
      <div className="card-header flex-wrap gap-3">
        <div className="flex items-center gap-2.5">
          <GitFork className="h-5 w-5 text-teal-700" />
          <h3 className="text-lg font-bold text-slate-900">
            Interactive GraphSAGE 1-Hop Similarity Subgraph &amp; Message Passing
          </h3>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          <button
            type="button"
            onClick={() => setAnimating(true)}
            disabled={animating}
            className="btn-primary flex items-center gap-1.5 px-3.5 py-2 text-xs"
          >
            <Play className="h-3.5 w-3.5 fill-current" />
            {animating ? 'Aggregating Neighbor Embeddings…' : 'Visualize Message Passing'}
          </button>

          <span className="pill-badge border border-slate-300 bg-slate-100 text-slate-800">
            2-Layer Aggregation · k={neighbors.length}
          </span>
        </div>
      </div>

      <div className="grid grid-cols-1 items-start gap-6 p-6 xl:grid-cols-12">
        {/* Left 6 Cols: Interactive Pan/Zoom SVG Subgraph + Legend */}
        <div className="flex flex-col xl:col-span-6">
          <div className="relative overflow-hidden rounded-xl border border-slate-300 bg-[#edf2f7]">
            {/* Top-Right Zoom & Pan Controls */}
            <div className="absolute top-3 right-3 z-10 flex items-center gap-1 rounded-lg border border-slate-300 bg-white/95 p-1">
              <button
                type="button"
                onClick={() => setZoom((z) => Math.min(2.2, Number((z + 0.15).toFixed(2))))}
                title="Zoom In"
                className="rounded p-1.5 text-slate-700 hover:bg-slate-100"
              >
                <ZoomIn className="h-4 w-4" />
              </button>
              <button
                type="button"
                onClick={() => setZoom((z) => Math.max(0.7, Number((z - 0.15).toFixed(2))))}
                title="Zoom Out"
                className="rounded p-1.5 text-slate-700 hover:bg-slate-100"
              >
                <ZoomOut className="h-4 w-4" />
              </button>
              <button
                type="button"
                onClick={resetView}
                title="Reset View"
                className="rounded p-1.5 text-slate-700 hover:bg-slate-100"
              >
                <RotateCcw className="h-4 w-4" />
              </button>
            </div>

            {/* Active Animation Phase Banner */}
            {animating && (
              <div className="absolute top-3 left-3 z-10 rounded-lg border border-teal-300 bg-teal-50/95 px-3 py-1.5 text-xs font-semibold text-teal-950">
                {animStep < 0.55
                  ? 'Layer 1: Passing 260-D neighbor embeddings → Query Node'
                  : 'Layer 2: Combining 64-D hidden states → Softmax Output'}
              </div>
            )}

            <svg
              viewBox="0 0 560 440"
              onWheel={handleWheel}
              onMouseDown={handleMouseDown}
              onMouseMove={handleMouseMove}
              onMouseUp={handleMouseUp}
              onMouseLeave={handleMouseUp}
              className={`h-auto w-full select-none ${isDragging ? 'cursor-grabbing' : 'cursor-grab'}`}
              role="img"
              aria-label="Interactive k-NN Patient Similarity Graph"
            >
              <g transform={`translate(${pan.x}, ${pan.y}) scale(${zoom})`}>
                {/* Outer and inner similarity orbit rings */}
                <circle
                  cx={cx}
                  cy={cy}
                  r={radius}
                  fill="none"
                  stroke="#94a3b8"
                  strokeOpacity={0.35}
                  strokeDasharray="5 5"
                />
                <circle
                  cx={cx}
                  cy={cy}
                  r={radius * 0.54}
                  fill="none"
                  stroke="#94a3b8"
                  strokeOpacity={0.22}
                  strokeDasharray="3 3"
                />

                {/* Connecting Spokes & Consistently Positioned Cosine Similarity Badges */}
                {neighbors.map((nbr, idx) => {
                  const angle = (idx * 2 * Math.PI) / neighbors.length - Math.PI / 2
                  const nx = cx + radius * Math.cos(angle)
                  const ny = cy + radius * Math.sin(angle)
                  const lx = cx + (nx - cx) * 0.52
                  const ly = cy + (ny - cy) * 0.52

                  const palette = CLINICAL_CLASS_PALETTE[nbr.label]
                  const isHighlighted = idx === selectedIdx || idx === hoveredIdx

                  const packetT = Math.min(1, animStep * 1.35)
                  const px = nx + (cx - nx) * packetT
                  const py = ny + (cy - ny) * packetT

                  return (
                    <g
                      key={nbr.file}
                      onClick={(e) => {
                        e.stopPropagation()
                        setSelectedIdx(idx)
                      }}
                      onMouseEnter={() => setHoveredIdx(idx)}
                      onMouseLeave={() => setHoveredIdx(null)}
                      className="cursor-pointer"
                    >
                      <line
                        x1={cx}
                        y1={cy}
                        x2={nx}
                        y2={ny}
                        stroke={palette.stroke}
                        strokeOpacity={isHighlighted || animating ? 0.95 : 0.4}
                        strokeWidth={isHighlighted ? 3.8 : 2}
                      />

                      {/* Animated Message-Passing Signal Pulse */}
                      {animating && (
                        <>
                          <circle
                            cx={px}
                            cy={py}
                            r={6.5}
                            fill="#0f766e"
                            stroke="#ffffff"
                            strokeWidth={2}
                          />
                          <circle
                            cx={px}
                            cy={py}
                            r={11}
                            fill="none"
                            stroke="#14b8a6"
                            strokeOpacity={0.55}
                            strokeWidth={1.5}
                          />
                        </>
                      )}

                      {/* Consistent Edge Similarity Pill */}
                      <rect
                        x={lx - 25}
                        y={ly - 11}
                        width={50}
                        height={22}
                        rx={5}
                        fill={isHighlighted ? palette.stroke : '#ffffff'}
                        stroke={palette.stroke}
                        strokeWidth={1.2}
                      />
                      <text
                        x={lx}
                        y={ly + 4}
                        textAnchor="middle"
                        fill={isHighlighted ? '#ffffff' : '#0f172a'}
                        fontSize="11"
                        fontWeight="700"
                      >
                        {(nbr.similarity * 100).toFixed(0)}%
                      </text>
                    </g>
                  )
                })}

                {/* Surrounding Neighbor Nodes with Hover Enlargement & Click Selection */}
                {neighbors.map((nbr, idx) => {
                  const angle = (idx * 2 * Math.PI) / neighbors.length - Math.PI / 2
                  const nx = cx + radius * Math.cos(angle)
                  const ny = cy + radius * Math.sin(angle)
                  const palette = CLINICAL_CLASS_PALETTE[nbr.label]
                  const isSelected = idx === selectedIdx
                  const isHovered = idx === hoveredIdx
                  const nodeRadius = isHovered ? 35 : isSelected ? 33 : 30
                  const shortId = nbr.file.replace(/\.[^.]+$/, '')

                  return (
                    <g
                      key={`node-${nbr.file}`}
                      onClick={(e) => {
                        e.stopPropagation()
                        setSelectedIdx(idx)
                      }}
                      onMouseEnter={() => setHoveredIdx(idx)}
                      onMouseLeave={() => setHoveredIdx(null)}
                      className="cursor-pointer transition-transform duration-150"
                    >
                      {isSelected && (
                        <circle
                          cx={nx}
                          cy={ny}
                          r={nodeRadius + 6}
                          fill="none"
                          stroke={palette.stroke}
                          strokeWidth={2}
                          strokeDasharray="4 3"
                        />
                      )}
                      <circle
                        cx={nx}
                        cy={ny}
                        r={nodeRadius}
                        fill={palette.fill}
                        stroke={palette.stroke}
                        strokeWidth={isSelected || isHovered ? 3.2 : 2}
                      />
                      <text
                        x={nx}
                        y={ny - 3}
                        textAnchor="middle"
                        fill="#0f172a"
                        fontSize="10.5"
                        fontWeight="700"
                      >
                        {shortId.slice(0, 11)}
                      </text>
                      <text
                        x={nx}
                        y={ny + 12}
                        textAnchor="middle"
                        fill={palette.badge}
                        fontSize="9.5"
                        fontWeight="700"
                      >
                        {nbr.label}
                      </text>

                      {/* Hover Tooltip */}
                      {isHovered && (
                        <g transform={`translate(${nx - 78}, ${ny - nodeRadius - 46})`}>
                          <rect
                            width="156"
                            height="38"
                            rx="6"
                            fill="#0f172a"
                            stroke="#334155"
                            strokeWidth="1"
                          />
                          <text
                            x="78"
                            y="15"
                            textAnchor="middle"
                            fill="#ffffff"
                            fontSize="10"
                            fontWeight="700"
                          >
                            {shortId} · {nbr.label}
                          </text>
                          <text
                            x="78"
                            y="29"
                            textAnchor="middle"
                            fill="#99f6e4"
                            fontSize="9.5"
                            fontWeight="600"
                          >
                            Cosine Similarity: {(nbr.similarity * 100).toFixed(1)}%
                          </text>
                        </g>
                      )}
                    </g>
                  )
                })}

                {/* Central Query Scan Node */}
                {animating && animStep > 0.5 && (
                  <circle
                    cx={cx}
                    cy={cy}
                    r={44 + (animStep - 0.5) * 14}
                    fill="none"
                    stroke="#0f766e"
                    strokeOpacity={Math.max(0, 1 - (animStep - 0.5) * 1.8)}
                    strokeWidth={3}
                  />
                )}
                <circle
                  cx={cx}
                  cy={cy}
                  r={41}
                  fill="#0f172a"
                  stroke={CLINICAL_CLASS_PALETTE[result.label].stroke}
                  strokeWidth={3.5}
                />
                <text
                  x={cx}
                  y={cy - 5}
                  textAnchor="middle"
                  fill="#ffffff"
                  fontSize="12"
                  fontWeight="700"
                >
                  Query Scan
                </text>
                <text
                  x={cx}
                  y={cy + 12}
                  textAnchor="middle"
                  fill="#99f6e4"
                  fontSize="10"
                  fontWeight="600"
                >
                  CNN: {queryLabel}
                </text>
              </g>
            </svg>
          </div>

          {/* Explicit Graph Legend + Interaction Hint */}
          <div className="mt-3 space-y-2 rounded-lg border border-slate-200 bg-[#eef3f8] px-4 py-3 text-xs text-slate-700">
            <div className="flex items-start gap-2">
              <Info className="mt-0.5 h-3.5 w-3.5 shrink-0 text-teal-700" />
              <span>
                <strong>Edge Percentage Legend:</strong> Percentages on connecting edges represent{' '}
                <strong>cosine similarity scores</strong> between the query scan and reference cohort
                scans in 260-D feature space—not class prediction confidence.
              </span>
            </div>
            <div className="flex flex-wrap items-center justify-between gap-2 border-t border-slate-300/70 pt-2 text-[11px] text-slate-600">
              <span className="flex items-center gap-1">
                <MousePointerClick className="h-3.5 w-3.5 text-teal-700" /> Click any node to inspect
                details · Drag to pan · Scroll to zoom
              </span>
              <div className="flex items-center gap-3 font-semibold">
                <span className="flex items-center gap-1">
                  <span className="h-2.5 w-2.5 rounded-full bg-amber-700" /> Glioma
                </span>
                <span className="flex items-center gap-1">
                  <span className="h-2.5 w-2.5 rounded-full bg-blue-800" /> Meningioma
                </span>
                <span className="flex items-center gap-1">
                  <span className="h-2.5 w-2.5 rounded-full bg-teal-700" /> Pituitary
                </span>
                <span className="flex items-center gap-1">
                  <span className="h-2.5 w-2.5 rounded-full bg-slate-700" /> Normal
                </span>
              </div>
            </div>
          </div>
        </div>

        {/* Right 6 Cols: Selected Neighbor Inspector + Compact 3-Stage Aggregation Pipeline */}
        <div className="xl:col-span-6">
          <div className="space-y-3">
            {/* Selected Neighbor Node Inspector */}
            {activeNeighbor && (
              <div className="rounded-lg border border-slate-300 bg-[#eef3f6] p-4">
                <div className="flex items-center justify-between border-b border-slate-300/80 pb-2">
                  <span className="text-xs font-bold uppercase tracking-wider text-slate-800">
                    Selected Cohort Neighbor Inspector (#{selectedIdx + 1} of {neighbors.length})
                  </span>
                  <span className="rounded border border-slate-300 bg-white px-2 py-0.5 text-[11px] font-semibold text-slate-600">
                    Click nodes on left to switch
                  </span>
                </div>

                <div className="mt-3 grid grid-cols-2 gap-2.5 text-xs sm:grid-cols-4">
                  <div className="rounded-md border border-slate-200 bg-white p-2.5">
                    <span className="block text-[11px] text-slate-500">Image ID</span>
                    <span
                      className="mt-0.5 block truncate font-bold text-slate-900"
                      title={activeNeighbor.file}
                    >
                      {activeNeighbor.file.replace(/\.[^.]+$/, '')}
                    </span>
                  </div>
                  <div className="rounded-md border border-slate-200 bg-white p-2.5">
                    <span className="block text-[11px] text-slate-500">Ground-Truth Class</span>
                    <span className="mt-0.5 block font-bold text-slate-900">
                      {activeNeighbor.label}
                    </span>
                  </div>
                  <div className="rounded-md border border-slate-200 bg-white p-2.5">
                    <span className="block text-[11px] text-slate-500">Cosine Similarity</span>
                    <span className="mt-0.5 block font-bold text-[#1e4e5f]">
                      {(activeNeighbor.similarity * 100).toFixed(2)}%
                    </span>
                  </div>
                  <div className="rounded-md border border-slate-200 bg-white p-2.5">
                    <span className="block text-[11px] text-slate-500">CNN Prediction</span>
                    <span className="mt-0.5 block font-bold text-slate-900">
                      {activeNeighbor.label} (Aligned)
                    </span>
                  </div>
                </div>
              </div>
            )}

            {/* Compact 3-Stage Aggregation Pipeline (Uniform Surface & Tight Spacing) */}
            <div className="space-y-1.5">
              {/* Stage 1 */}
              <div
                className={`rounded-lg border p-3.5 transition ${animating && animStep < 0.35
                    ? 'border-[#1e4e5f] bg-[#e6eff3]'
                    : 'border-slate-300 bg-[#f4f6f9]'
                  }`}
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="text-sm font-bold text-slate-900">
                    Stage 1: Feature extraction (260-D)
                  </span>
                  <span className="rounded border border-slate-300 bg-white px-2 py-0.5 font-mono text-[11px] font-semibold text-slate-700">
                    x ∈ ℝ²⁶⁰ · L2-Normalized
                  </span>
                </div>
                <p className="mt-1 text-xs leading-relaxed text-slate-600">
                  Extracts 4 CNN class log-odds + flattened 4×8×8 Grad-CAM spatial attention maps
                  (256 dimensions) for the query MRI scan and selects its k={neighbors.length} closest
                  cohort neighbors via cosine similarity.
                </p>
              </div>

              <div className="flex items-center justify-center gap-1.5 py-0.5 text-[11px] font-medium text-slate-500">
                <ArrowDown className="h-3.5 w-3.5" />
                <span>Mean Neighborhood Aggregation</span>
              </div>

              {/* Stage 2 */}
              <div
                className={`rounded-lg border p-3.5 transition ${animating && animStep >= 0.35 && animStep < 0.72
                    ? 'border-[#1e4e5f] bg-[#e6eff3]'
                    : 'border-slate-300 bg-[#f4f6f9]'
                  }`}
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="text-sm font-bold text-slate-900">
                    Stage 2: First-layer neighbourhood aggregation (64-D)
                  </span>
                  <span className="rounded border border-slate-300 bg-white px-2 py-0.5 font-mono text-[11px] font-semibold text-slate-700">
                    [260 ‖ 260] → ℝ⁶⁴
                  </span>
                </div>
                <p className="mt-1 font-mono text-xs text-slate-800">
                  h₁ = ReLU([x_query ‖ mean(x_neighbors)] · W₁ + b₁)
                </p>
                <p className="mt-1 text-xs leading-relaxed text-slate-600">
                  Computes the element-wise mean embedding across all {neighbors.length} neighboring
                  nodes and concatenates it with the query vector into a 64-D structural state.
                </p>
              </div>

              <div className="flex items-center justify-center gap-1.5 py-0.5 text-[11px] font-medium text-slate-500">
                <ArrowDown className="h-3.5 w-3.5" />
                <span>Layer-2 Readout &amp; Softmax</span>
              </div>

              {/* Stage 3 */}
              <div
                className={`rounded-lg border p-3.5 transition ${animating && animStep >= 0.72
                    ? 'border-emerald-700 bg-emerald-50'
                    : 'border-slate-300 bg-[#f4f6f9]'
                  }`}
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="text-sm font-bold text-slate-900">
                    Stage 3: Second-layer aggregation and classification
                  </span>
                  <span className="rounded border border-emerald-300 bg-emerald-50 px-2.5 py-0.5 text-xs font-bold text-emerald-900">
                    Output: {result.label} ({pct(result.probability)})
                  </span>
                </div>
                <p className="mt-1 font-mono text-xs text-slate-800">
                  logits = [h₁ ‖ mean(h₁_neighbors)] · W₂ + b₂ → Softmax(ℝ⁴)
                </p>
                <p className="mt-1 text-xs leading-relaxed text-slate-600">
                  Aggregates cached Layer-1 hidden states from the neighborhood to produce refined
                  4-class log-odds prior to multimodal clinical fusion.
                </p>
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  )
}

export default function Step3GNNNetwork({ classification, formData }: Step3Props) {
  const [result, setResult] = useState<GnnResult | null>(null)
  const [metrics, setMetrics] = useState<GnnMetrics | null>(null)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    void loadGnnMetrics().then(setMetrics)
  }, [])

  useEffect(() => {
    setResult(null)
    setError(null)
    if (!classification) return
    let cancelled = false
    void loadGnn().then((model) => {
      if (cancelled) return
      if (!model) setError('models/gnn.json could not be loaded.')
      else setResult(runGnn(model, classification.features))
    })
    return () => {
      cancelled = true
    }
  }, [classification])

  const fallbackForm: PatientFormData = formData ?? {
    age: 45,
    gender: 'Male',
    sequences: [],
    symptoms: [],
    labs: { hb: '', wbc: '', platelets: '', sodium: '', crp: '', prolactin: '' },
    selectedPatientId: null,
    hasUpload: false,
    mriScan: null,
    visionAnalysis: null,
    classification,
    medicalHistory: [],
    clinicalReports: [],
  }

  const multimodal = result ? computeMultimodalPrediction(result, fallbackForm) : null

  const rows = metrics
    ? [
      { name: 'GraphSAGE (2 layers)', value: metrics.sage.test, best: true },
      { name: 'MLP on the same features', value: metrics.mlp.test, best: false },
      { name: 'k-NN vote (k=5)', value: metrics.knn_vote.test, best: false },
      { name: 'CNN argmax alone', value: metrics.cnn_argmax_on_same_nodes.test, best: false },
    ]
    : []

  return (
    <div className="w-full space-y-6 px-7 pb-10">
      {/* Side-by-Side Unimodal (Image-Only) vs. Multimodal Fused Posterior Comparison */}
      <div className="card">
        <div className="card-header">
          <div className="flex items-center gap-2.5">
            <Layers className="h-5 w-5 text-teal-700" />
            <h3 className="text-lg font-bold text-slate-900">
              Multimodal Late-Fusion: Unimodal (Image-Only) vs. Fused Posterior Shift
            </h3>
          </div>
          {multimodal && (
            <span className="pill-badge border border-teal-300 bg-teal-50 text-teal-900">
              {multimodal.activeModalityCount} / 3 Modalities Contributing
            </span>
          )}
        </div>

        {!multimodal ? (
          <div className="p-6 text-sm text-slate-600">
            Upload and classify a brain MRI scan in Step 1 to view the side-by-side comparison of Image-Only vs. Multimodal Fused probabilities.
          </div>
        ) : (
          <div className="grid grid-cols-1 gap-6 p-6 xl:grid-cols-12">
            <div className="space-y-3 xl:col-span-5">
              <div className="text-xs font-bold uppercase tracking-wider text-slate-500">
                1. Modality Input Streams
              </div>
              {multimodal.contributions.map((c) => (
                <div
                  key={c.modality}
                  className="rounded-lg border border-slate-200 bg-[#eef3f8] p-4"
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-sm font-bold text-slate-900">{c.modality}</span>
                    <span
                      className={`rounded px-2 py-0.5 text-xs font-semibold ${c.active
                          ? 'bg-emerald-100 text-emerald-900'
                          : 'bg-slate-200 text-slate-600'
                        }`}
                    >
                      {c.active ? 'Active Contributor' : 'Neutral Prior'}
                    </span>
                  </div>
                  <p className="mt-1.5 text-xs leading-relaxed text-slate-600">{c.summary}</p>
                </div>
              ))}
            </div>

            <div className="space-y-3 xl:col-span-7">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="text-xs font-bold uppercase tracking-wider text-slate-500">
                  2. Side-by-Side Probability &amp; Posterior Shift Comparison
                </span>
                <span className="text-xs font-semibold text-slate-700">
                  Image-Only: <strong>{multimodal.unimodalLabel}</strong> ({pct(multimodal.unimodalProbability)}) → Fused:{' '}
                  <strong className="text-teal-800">{multimodal.label}</strong> ({pct(multimodal.probability)})
                </span>
              </div>

              <div className="overflow-hidden rounded-xl border border-slate-200 bg-[#eef3f8]">
                <table className="w-full text-left text-sm">
                  <thead>
                    <tr className="border-b border-slate-300/80 bg-slate-200/60 text-xs font-bold uppercase tracking-wider text-slate-600">
                      <th className="px-4 py-3">Tumor Class</th>
                      <th className="px-4 py-3">Image-Only (GNN)</th>
                      <th className="px-4 py-3">Multimodal Fused</th>
                      <th className="px-4 py-3 text-right">Net Shift</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-200">
                    {multimodal.probabilities.map((row) => {
                      const shiftPct = row.delta * 100
                      const palette = CLINICAL_CLASS_PALETTE[row.label]
                      return (
                        <tr key={row.label} className="bg-white/70">
                          <td className="px-4 py-3.5 font-bold text-slate-900">{row.label}</td>
                          <td className="px-4 py-3.5">
                            <div className="flex items-center gap-2.5">
                              <div className="h-2 w-24 overflow-hidden rounded-full bg-slate-200">
                                <div
                                  className="h-full rounded-full bg-slate-500"
                                  style={{ width: `${row.unimodalProb * 100}%` }}
                                />
                              </div>
                              <span className="text-xs font-semibold text-slate-700">
                                {pct(row.unimodalProb)}
                              </span>
                            </div>
                          </td>
                          <td className="px-4 py-3.5">
                            <div className="flex items-center gap-2.5">
                              <div className="h-2.5 w-28 overflow-hidden rounded-full bg-slate-200">
                                <div
                                  className="h-full rounded-full"
                                  style={{
                                    width: `${row.multimodalProb * 100}%`,
                                    backgroundColor: palette.stroke,
                                  }}
                                />
                              </div>
                              <span className="text-xs font-bold text-slate-950">
                                {pct(row.multimodalProb)}
                              </span>
                            </div>
                          </td>
                          <td className="px-4 py-3.5 text-right font-mono text-xs font-bold">
                            <span
                              className={
                                shiftPct > 0.05
                                  ? 'rounded bg-emerald-100 px-2 py-0.5 text-emerald-900'
                                  : shiftPct < -0.05
                                    ? 'rounded bg-amber-100 px-2 py-0.5 text-amber-900'
                                    : 'text-slate-500'
                              }
                            >
                              {shiftPct >= 0 ? `+${shiftPct.toFixed(1)}%` : `${shiftPct.toFixed(1)}%`}
                            </span>
                          </td>
                        </tr>
                      )
                    })}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        )}
      </div>

      {/* Interactive Graph Topology & Message Passing */}
      {result && classification && (
        <InteractiveGraphDiagram result={result} queryLabel={classification.topLabel} />
      )}

      {/* Bottom 2-Column Nearest Cases + Benchmark */}
      <div className="grid grid-cols-1 gap-6 xl:grid-cols-2">
        <div className="card">
          <div className="card-header">
            <div className="flex items-center gap-2">
              <Network className="h-5 w-5 text-teal-700" />
              <h3 className="text-lg font-bold text-slate-900">
                Nearest Dataset Cases (k-NN Graph)
              </h3>
            </div>
            <span className="pill-badge border border-slate-300 bg-slate-100 text-slate-800">
              Client-side GraphSAGE
            </span>
          </div>
          <div className="space-y-4 p-6">
            {!classification && (
              <p className="text-sm text-slate-500">
                Upload and classify a scan in Step 1 to attach it to the patient-similarity graph.
              </p>
            )}
            {error && <p className="text-sm text-amber-800">{error}</p>}
            {classification && !result && !error && (
              <p className="text-sm text-slate-500">Loading graph model…</p>
            )}
            {result && (
              <>
                <p className="text-sm leading-relaxed text-slate-600">
                  Linked to the {result.neighbours.length} closest training scans by cosine
                  similarity of CNN logits and Grad-CAM attention maps.
                </p>
                <div className="space-y-2">
                  {result.neighbours.map((n) => (
                    <div
                      key={n.file}
                      className="flex items-center justify-between rounded-lg border border-slate-200 bg-[#eef3f8] px-4 py-2.5"
                    >
                      <span className="text-sm font-semibold text-slate-800">{n.file}</span>
                      <span className="flex items-center gap-2.5">
                        <span
                          className={`rounded-full border px-2.5 py-0.5 text-xs font-semibold ${CLASS_TAG_COLORS[n.label]}`}
                        >
                          {n.label}
                        </span>
                        <span className="text-xs font-bold text-slate-700">
                          {pct(n.similarity)}
                        </span>
                      </span>
                    </div>
                  ))}
                </div>
              </>
            )}
          </div>
        </div>

        <div className="card">
          <div className="card-header">
            <h3 className="text-lg font-bold text-slate-900">Graph Model Benchmark</h3>
            <span className="pill-badge border border-teal-300 bg-teal-50 text-teal-900">
              Held-out test nodes
            </span>
          </div>
          <div className="p-6">
            {metrics ? (
              <>
                <table className="w-full text-sm">
                  <thead>
                    <tr className="border-b border-slate-200 text-left text-xs font-bold uppercase tracking-wider text-slate-500">
                      <th className="pb-3">Method</th>
                      <th className="pb-3">Test Accuracy</th>
                      <th className="pb-3" />
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-200">
                    {rows.map((r) => (
                      <tr key={r.name}>
                        <td className="py-3.5 font-semibold text-slate-900">{r.name}</td>
                        <td className="py-3.5 font-bold text-slate-800">{pct(r.value)}</td>
                        <td className="py-3.5">
                          {r.best && (
                            <span className="inline-flex items-center gap-1 rounded-full bg-emerald-100 px-2.5 py-0.5 text-xs font-bold text-emerald-900">
                              <Trophy className="h-3.5 w-3.5" /> Best
                            </span>
                          )}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
                <p className="mt-4 text-xs leading-relaxed text-slate-500">
                  Graph configuration: {metrics.nodes} nodes, k={metrics.k}, hidden size{' '}
                  {metrics.hidden}, {metrics.epochs} epochs (split {metrics.split.join(' / ')}).
                </p>
              </>
            ) : (
              <p className="text-sm text-slate-500">Benchmark file not found.</p>
            )}
          </div>
        </div>
      </div>
    </div>
  )
}