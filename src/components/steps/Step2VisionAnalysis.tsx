import { useEffect, useState } from 'react'
import { AlertTriangle, ChevronDown, ChevronUp, ImageIcon, Info, LineChart } from 'lucide-react'
import MRIScanImage from '../mri/MRIScanImage'
import { CLASS_COLORS, CLASS_TAG_COLORS } from '../../data/mockData'
import { loadModelMetrics, type ModelMetrics } from '../../lib/modelMetrics'
import type { ClassificationResult, VisionAnalysis } from '../../types'

interface Step2Props {
  analysis: VisionAnalysis | null
  fileName: string | null
  classification: ClassificationResult | null
  classifying: boolean
  classificationError: string | null
}

interface PanelSpec {
  key: 'original' | 'segmentation' | 'gradcam'
  title: string
  subtitle: string
  caption: string
  method: string | null
}

function PipelinePanel({
  spec,
  analysis,
  classification,
}: {
  spec: PanelSpec
  analysis: VisionAnalysis | null
  classification: ClassificationResult | null
}) {
  const src =
    spec.key === 'original'
      ? analysis?.originalDataUrl
      : spec.key === 'segmentation'
        ? analysis?.segmentation.dataUrl
        : classification?.gradcam.dataUrl

  return (
    <div className="card flex flex-col justify-between overflow-hidden">
      <div className="card-header flex-col items-start gap-1">
        <div className="flex items-center gap-2">
          <ImageIcon className="h-4 w-4 text-teal-700" />
          <h3 className="text-lg font-bold text-slate-900">{spec.title}</h3>
        </div>
        <p className="text-xs font-medium uppercase tracking-wider text-slate-500">{spec.subtitle}</p>
      </div>

      <div className="flex flex-1 flex-col justify-between p-5">
        <div className="mx-auto aspect-square w-full max-w-[340px] overflow-hidden rounded-xl bg-slate-950 ring-1 ring-slate-300">
          <MRIScanImage mode={spec.key} src={src ?? undefined} alt={spec.title} />
        </div>
        <div className="mt-3.5 text-center">
          <p className="text-sm font-semibold text-slate-800">{spec.caption}</p>
          {spec.method && (
            <p className="mt-2 rounded-lg border border-slate-200 bg-[#eef3f8] px-3 py-2 text-xs leading-relaxed text-slate-600">
              {spec.method}
            </p>
          )}
        </div>
      </div>
    </div>
  )
}

function ConfusionMatrix({ metrics, classes }: { metrics: ModelMetrics; classes: string[] }) {
  return (
    <div className="mx-6 mb-6 rounded-xl border border-slate-200 bg-[#eef3f8] p-5">
      <div className="mb-4 text-sm font-bold text-slate-800">
        Confusion Matrix — Held-Out Test Split (Rows = True, Columns = Predicted)
      </div>
      <div className="overflow-x-auto">
        <table className="w-full border-collapse text-center text-xs">
          <thead>
            <tr>
              <th className="p-2" />
              {classes.map((c) => (
                <th key={c} className="p-2 font-semibold text-slate-600">
                  {c}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {metrics.confusion_matrix.map((row, i) => {
              const total = row.reduce((sum, v) => sum + v, 0)
              return (
                <tr key={classes[i]}>
                  <th className="p-2 text-left font-semibold text-slate-600">{classes[i]}</th>
                  {row.map((value, j) => (
                    <td
                      key={classes[j]}
                      className={
                        i === j
                          ? 'rounded-md bg-teal-100 p-2.5 font-bold text-teal-900'
                          : 'rounded-md bg-white/80 p-2.5 text-slate-600'
                      }
                    >
                      {value}
                      <span className="block text-[11px] text-slate-500">
                        {total ? ((value / total) * 100).toFixed(0) : 0}%
                      </span>
                    </td>
                  ))}
                </tr>
              )
            })}
          </tbody>
        </table>
      </div>
    </div>
  )
}

export default function Step2VisionAnalysis({
  analysis,
  fileName,
  classification,
  classifying,
  classificationError,
}: Step2Props) {
  const [metrics, setMetrics] = useState<ModelMetrics | null>(null)
  const [showNote, setShowNote] = useState(false)

  useEffect(() => {
    void loadModelMetrics().then(setMetrics)
  }, [])

  const panels: PanelSpec[] = [
    {
      key: 'original',
      title: '1. Original MRI Slice',
      subtitle: 'Input acquisition',
      caption: fileName
        ? `${fileName} (${analysis?.width}×${analysis?.height}px)`
        : 'Placeholder illustration',
      method: null,
    },
    {
      key: 'segmentation',
      title: '2. Heuristic Lesion Mask',
      subtitle: 'Otsu + morphology',
      caption: analysis
        ? `Estimated region: ${analysis.segmentation.lesionAreaPercent}% of frame`
        : 'No scan analysed',
      method: analysis?.segmentation.method ?? null,
    },
    {
      key: 'gradcam',
      title: '3. Grad-CAM Attention',
      subtitle: 'CNN spatial localization',
      caption: classification
        ? `${classification.topLabel} — peak at (${classification.gradcam.peak.x}, ${classification.gradcam.peak.y}) on ${classification.gradcam.gridSize}×${classification.gradcam.gridSize} grid`
        : 'Awaiting classification',
      method: classification?.method ?? null,
    },
  ]

  return (
    <div className="w-full space-y-6 px-7 pb-10">
      {analysis ? (
        <div className="rounded-xl border border-slate-300 bg-[#f9fbfd] px-5 py-3.5">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="text-sm text-slate-700">
              Visual feature extraction &amp; Grad-CAM spatial attention for{' '}
              <strong className="text-slate-950">{fileName}</strong>
            </div>
            <button
              type="button"
              onClick={() => setShowNote((prev) => !prev)}
              className="inline-flex items-center gap-1.5 rounded-lg border border-teal-700/30 bg-teal-50 px-3 py-1.5 text-xs font-semibold text-teal-900 transition hover:bg-teal-100"
            >
              <Info className="h-3.5 w-3.5" />
              <span>Methodology &amp; Mask Note</span>
              {showNote ? (
                <ChevronUp className="h-3.5 w-3.5" />
              ) : (
                <ChevronDown className="h-3.5 w-3.5" />
              )}
            </button>
          </div>

          {showNote && (
            <div className="mt-3 space-y-2 border-t border-slate-200 pt-3 text-xs leading-relaxed text-slate-600">
              <p>
                All three panels are computed client-side in your browser from{' '}
                <strong>{fileName}</strong>. The classifier and Grad-CAM heatmap are outputs of the
                trained CNN running on ONNX Runtime Web; the lesion mask uses classical Otsu
                thresholding.
              </p>
              <p className="text-amber-800">
                Note: The Otsu mask is a classical heuristic (not a learned pixel segmentation, as
                training data provides image-level labels only). Rely primarily on the Grad-CAM
                attention map for tumor localization.
              </p>
            </div>
          )}
        </div>
      ) : (
        <div className="card flex items-center gap-3 border-amber-300 bg-amber-50 p-4">
          <AlertTriangle className="h-4 w-4 shrink-0 text-amber-700" />
          <p className="text-sm text-slate-800">
            No uploaded scan attached. Upload a brain MRI in Step 1 to run live inference.
          </p>
        </div>
      )}

      <div className="grid grid-cols-1 gap-6 md:grid-cols-3">
        {panels.map((spec) => (
          <PipelinePanel
            key={spec.key}
            spec={spec}
            analysis={analysis}
            classification={classification}
          />
        ))}
      </div>

      <div className="card">
        <div className="card-header">
          <div className="flex items-center gap-2">
            <LineChart className="h-5 w-5 text-teal-700" />
            <h3 className="text-lg font-bold text-slate-900">CNN Classification Output</h3>
          </div>
          {classification && (
            <span className="pill-badge border border-teal-300 bg-teal-50 text-teal-900">
              ONNX Runtime · {classification.inferenceMs.toFixed(0)} ms
            </span>
          )}
        </div>

        {classifying && (
          <div className="flex items-center gap-3 px-6 py-8">
            <div className="h-5 w-5 animate-spin rounded-full border-2 border-teal-700 border-t-transparent" />
            <p className="text-sm text-slate-700">Running ONNX model inference…</p>
          </div>
        )}

        {!classifying && classificationError && (
          <div className="mx-6 my-5 flex items-start gap-3 rounded-xl border border-red-200 bg-red-50 p-4">
            <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-red-700" />
            <p className="text-sm text-red-800">Classifier error: {classificationError}</p>
          </div>
        )}

        {!classifying && !classificationError && !classification && (
          <div className="px-6 py-8">
            <p className="text-sm text-slate-500">
              Upload a brain MRI in Step 1 to run client-side classification.
            </p>
          </div>
        )}

        {classification && (
          <>
            <div className="grid grid-cols-1 gap-6 p-6 lg:grid-cols-2">
              <div>
                <div className="mb-1 text-xs font-semibold uppercase tracking-wider text-slate-500">
                  Predicted Class
                </div>
                <div
                  className="text-3xl font-bold"
                  style={{ color: CLASS_COLORS[classification.topLabel] }}
                >
                  {classification.topLabel}
                </div>
              </div>
              <div>
                <div className="mb-1 text-xs font-semibold uppercase tracking-wider text-slate-500">
                  Model Confidence
                </div>
                <div className="mb-2 h-3 overflow-hidden rounded-full bg-slate-200">
                  <div
                    className="h-full rounded-full"
                    style={{
                      width: `${classification.topProbability * 100}%`,
                      backgroundColor: CLASS_COLORS[classification.topLabel],
                    }}
                  />
                </div>
                <div className="text-2xl font-bold text-slate-900">
                  {(classification.topProbability * 100).toFixed(1)}%
                </div>
              </div>
            </div>

            <div className="mx-6 mb-6 rounded-xl border border-slate-200 bg-[#eef3f8] p-5">
              <div className="mb-4 text-sm font-bold text-slate-800">
                4-Class Probability Distribution
              </div>
              <div className="space-y-3">
                {classification.scores.map((score) => (
                  <div key={score.label} className="flex items-center gap-3">
                    <span className="w-28 text-sm font-semibold text-slate-800">{score.label}</span>
                    <div className="relative h-3 flex-1 overflow-hidden rounded-full bg-slate-200">
                      <div
                        className="absolute inset-y-0 left-0 rounded-full"
                        style={{
                          width: `${score.probability * 100}%`,
                          backgroundColor: CLASS_COLORS[score.label],
                        }}
                      />
                    </div>
                    <span className="w-16 text-right text-sm font-bold text-slate-900">
                      {(score.probability * 100).toFixed(1)}%
                    </span>
                  </div>
                ))}
              </div>
            </div>
          </>
        )}
      </div>

      {analysis && (
        <div className="card">
          <div className="card-header">
            <h3 className="text-lg font-bold text-slate-900">Image Region Measurements</h3>
          </div>
          <div className="grid grid-cols-2 gap-4 p-6 lg:grid-cols-5">
            {[
              { label: 'Heuristic Mask Area', value: `${analysis.segmentation.lesionAreaPercent}%` },
              { label: 'Brain Frame Area', value: `${analysis.segmentation.headAreaPercent}%` },
              { label: 'Mask Pixels', value: analysis.segmentation.lesionPixels.toLocaleString() },
              {
                label: 'Mean Intensity',
                value: analysis.segmentation.meanLesionIntensity.toFixed(1),
              },
              {
                label: 'Bounding Box',
                value: analysis.segmentation.boundingBox
                  ? `${analysis.segmentation.boundingBox.w}×${analysis.segmentation.boundingBox.h}`
                  : 'none',
              },
            ].map((item) => (
              <div
                key={item.label}
                className="rounded-xl border border-slate-200 bg-[#eef3f8] px-4 py-4 text-center"
              >
                <div className="text-xs font-semibold text-slate-600">{item.label}</div>
                <div className="mt-1.5 text-xl font-bold text-teal-800">{item.value}</div>
              </div>
            ))}
          </div>
        </div>
      )}

      <div className="card">
        <div className="card-header">
          <div className="flex items-center gap-2">
            <LineChart className="h-5 w-5 text-teal-700" />
            <h3 className="text-lg font-bold text-slate-900">Held-Out Test Benchmark</h3>
          </div>
          {metrics && (
            <span className="pill-badge border border-emerald-300 bg-emerald-50 text-emerald-900">
              Stratified 15% Test Split
            </span>
          )}
        </div>

        {!metrics ? (
          <div className="px-6 py-8">
            <p className="text-sm text-slate-500">Loading models/metrics.json…</p>
          </div>
        ) : (
          <>
            <div className="grid grid-cols-2 gap-4 p-6 lg:grid-cols-4">
              {[
                { label: 'Test Accuracy', value: `${(metrics.test_accuracy * 100).toFixed(1)}%` },
                { label: 'Validation Accuracy', value: `${(metrics.val_accuracy * 100).toFixed(1)}%` },
                { label: 'Parameters', value: metrics.parameters.toLocaleString() },
                { label: 'Best Epoch', value: String(metrics.best_epoch) },
              ].map((item) => (
                <div
                  key={item.label}
                  className="rounded-xl border border-slate-200 bg-[#eef3f8] px-4 py-4 text-center"
                >
                  <div className="text-xs font-semibold text-slate-600">{item.label}</div>
                  <div className="mt-1.5 text-xl font-bold text-teal-800">{item.value}</div>
                </div>
              ))}
            </div>

            <div className="grid grid-cols-2 gap-4 px-6 pb-6 sm:grid-cols-4">
              {Object.entries(metrics.per_class).map(([label, stats]) => (
                <div
                  key={label}
                  className={`rounded-xl border px-4 py-4 text-center ${CLASS_TAG_COLORS[label as keyof typeof CLASS_TAG_COLORS]
                    }`}
                >
                  <div className="text-xs font-bold uppercase tracking-wider opacity-90">
                    {label}
                  </div>
                  <div className="mt-1 text-xl font-bold">
                    {(stats.accuracy * 100).toFixed(1)}%
                  </div>
                  <div className="text-xs opacity-75">n = {stats.support}</div>
                </div>
              ))}
            </div>

            <ConfusionMatrix metrics={metrics} classes={Object.keys(metrics.per_class)} />
          </>
        )}
      </div>
    </div>
  )
}