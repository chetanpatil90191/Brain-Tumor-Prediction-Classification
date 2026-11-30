import {

  ChevronDown,
  ChevronUp,
  FileText,
  Printer,
  ShieldAlert,
} from 'lucide-react'
import { loadGnn, runGnn } from '../../lib/gnn'
import { loadGnnMetrics } from '../../lib/gnnMetrics'
import { loadModelMetrics } from '../../lib/modelMetrics'
import { computeMultimodalPrediction } from '../../lib/multimodal'
import {
  generateEvidenceReport,
  getClinicalGuidance,
  retrieveEvidence,
} from '../../lib/rag'
import { useEffect, useState } from 'react'
import type { GnnResult, PatientFormData, TumorClass } from '../../types'

interface Step4Props {
  formData: PatientFormData
}

export default function Step4RAGReport({ formData }: Step4Props) {
  const handlePrint = () => window.print()
  const classification = formData.classification
  const documents = [...formData.medicalHistory, ...formData.clinicalReports]
  const hasReadableDocuments = documents.some(
    (document) => document.status === 'ready' && Boolean(document.extractedText?.trim()),
  )

  const [showCitations, setShowCitations] = useState(false)
  const [testAccuracy, setTestAccuracy] = useState<number | null>(null)
  useEffect(() => {
    void loadModelMetrics().then((m) => {
      if (m) setTestAccuracy(m.test_accuracy * 100)
    })
  }, [])

  const [gnn, setGnn] = useState<GnnResult | null>(null)
  const [gnnAccuracy, setGnnAccuracy] = useState<number | null>(null)
  useEffect(() => {
    void loadGnnMetrics().then((m) => {
      if (m) setGnnAccuracy(m.sage.test * 100)
    })
  }, [])
  useEffect(() => {
    setGnn(null)
    if (!classification) return
    void loadGnn().then((model) => {
      if (model) setGnn(runGnn(model, classification.features))
    })
  }, [classification])

  const multimodal = gnn ? computeMultimodalPrediction(gnn, formData) : null
  const finalLabel: TumorClass =
    multimodal?.label ?? classification?.topLabel ?? 'Meningioma'
  const finalProb = multimodal
    ? multimodal.probability
    : (classification?.topProbability ?? 0)

  const agree =
    classification && multimodal
      ? classification.topLabel === multimodal.label
      : null

  const guidance = classification
    ? getClinicalGuidance(finalLabel, finalProb, gnn)
    : null
  const passages = classification
    ? retrieveEvidence(documents, finalLabel, formData.symptoms)
    : []
  const generatedReport = classification
    ? generateEvidenceReport(
      finalLabel,
      finalProb,
      passages,
      hasReadableDocuments,
      { formData, classification, gnn },
    )
    : ''

  if (!classification || !guidance) {
    return (
      <div className="w-full px-7 pb-8">
        <div className="card p-6 text-base text-slate-700">
          No scan has been classified yet. Upload a scan in Step 1 to generate the clinical consultation report.
        </div>
      </div>
    )
  }

  const reportDate = new Date().toLocaleDateString('en-GB', {
    day: '2-digit',
    month: 'short',
    year: 'numeric',
  })

  return (
    <div className="w-full px-7 pb-12">
      {/* Formal Clinical Consultation Sheet */}
      <article className="mx-auto max-w-6xl overflow-hidden rounded-xl border border-slate-300 bg-[#fcfdfe] shadow-sm">
        {/* Document Header Banner */}
        <div className="flex flex-wrap items-start justify-between gap-4 border-b-2 border-slate-800 bg-[#f1f5f9] px-8 py-6">
          <div>
            <div className="flex items-center gap-2 text-xs font-bold uppercase tracking-widest text-teal-800">
              <FileText className="h-4 w-4" />
              <span>Neuro-Oncology AI Screening Consultation</span>
            </div>
            <h2 className="mt-1 text-2xl font-bold tracking-tight text-slate-950">
              Multimodal Brain MRI Diagnostic Report
            </h2>
            <p className="mt-1 text-xs text-slate-600">
              WHO CNS5 Reference-Grounded Synthesis · Generated {reportDate} · Local Client Pipeline
            </p>
          </div>

          <button
            type="button"
            onClick={handlePrint}
            className="btn-primary no-print flex items-center gap-2 px-4 py-2.5 text-sm"
          >
            <Printer className="h-4 w-4" />
            Print / Export PDF
          </button>
        </div>

        {/* Section I: Patient Demographics & Study Metadata Table */}
        <section className="border-b border-slate-200 px-8 py-5">
          <h3 className="mb-3 text-xs font-bold uppercase tracking-wider text-slate-500">
            I. Patient &amp; Acquisition Summary
          </h3>
          <div className="grid grid-cols-2 gap-x-8 gap-y-3 text-sm sm:grid-cols-4">
            <div>
              <span className="block text-xs text-slate-500">Age / Biological Sex</span>
              <span className="font-bold text-slate-900">
                {formData.age} Years / {formData.gender}
              </span>
            </div>
            <div className="min-w-0">
              <span className="block text-xs text-slate-500">Study File</span>
              <span className="block break-all font-bold text-slate-900">
                {formData.mriScan?.fileName ?? 'Synthetic Preset'}
              </span>
            </div>
            <div>
              <span className="block text-xs text-slate-500">MRI Sequences</span>
              <span className="font-bold text-slate-900">
                {formData.sequences.join(', ') || 'Standard Axial'}
              </span>
            </div>
            <div>
              <span className="block text-xs text-slate-500">Presenting Symptoms</span>
              <span className="font-bold text-slate-900">
                {formData.symptoms.length > 0 ? formData.symptoms.join(', ') : 'None documented'}
              </span>
            </div>
          </div>
        </section>

        {/* Section II: Quantitative Multimodal Classification Findings */}
        <section className="border-b border-slate-200 px-8 py-6">
          <h3 className="mb-3 text-xs font-bold uppercase tracking-wider text-slate-500">
            II. Quantitative Multimodal Findings
          </h3>

          <div className="overflow-hidden rounded-lg border border-slate-300">
            <table className="w-full text-left text-sm">
              <thead className="border-b border-slate-300 bg-slate-100 text-xs font-bold uppercase tracking-wider text-slate-600">
                <tr>
                  <th className="px-4 py-2.5">Analytical Stage</th>
                  <th className="px-4 py-2.5">Primary Finding</th>
                  <th className="px-4 py-2.5">Confidence</th>
                  <th className="px-4 py-2.5">Input Basis</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-200 bg-white">
                <tr>
                  <td className="px-4 py-3 font-semibold text-slate-800">1. Vision CNN Backbone</td>
                  <td className="px-4 py-3 font-bold text-slate-900">{classification.topLabel}</td>
                  <td className="px-4 py-3 font-semibold text-slate-700">
                    {(classification.topProbability * 100).toFixed(1)}%
                  </td>
                  <td className="px-4 py-3 text-xs text-slate-600">2D MRI slice + Grad-CAM</td>
                </tr>
                <tr>
                  <td className="px-4 py-3 font-semibold text-slate-800">
                    2. GraphSAGE Neighborhood
                  </td>
                  <td className="px-4 py-3 font-bold text-slate-900">
                    {gnn ? gnn.label : classification.topLabel}
                  </td>
                  <td className="px-4 py-3 font-semibold text-slate-700">
                    {gnn ? `${(gnn.probability * 100).toFixed(1)}%` : '—'}
                  </td>
                  <td className="px-4 py-3 text-xs text-slate-600">
                    k=5 cosine-similar historical cohort
                  </td>
                </tr>
                <tr className="bg-teal-50/60">
                  <td className="px-4 py-3 font-bold text-teal-950">
                    3. Final Multimodal Posterior ({multimodal?.activeModalityCount ?? 1}/3 streams)
                  </td>
                  <td className="px-4 py-3 text-base font-bold text-teal-900">{finalLabel}</td>
                  <td className="px-4 py-3 font-bold text-teal-900">
                    {(finalProb * 100).toFixed(1)}%
                  </td>
                  <td className="px-4 py-3 text-xs font-medium text-teal-900">
                    {agree === null
                      ? 'MRI + Clinical'
                      : agree
                        ? 'Cross-Modality Consensus'
                        : 'Clinical Shift Flagged'}
                  </td>
                </tr>
              </tbody>
            </table>
          </div>

          {multimodal && (
            <div className="mt-4 grid grid-cols-1 gap-3 md:grid-cols-3">
              {multimodal.contributions.map((c) => (
                <div
                  key={c.modality}
                  className="rounded-lg border border-slate-200 bg-slate-50 px-3.5 py-2.5 text-xs"
                >
                  <div className="flex items-center justify-between font-bold text-slate-800">
                    <span>{c.modality}</span>
                    <span className={c.active ? 'text-emerald-700' : 'text-slate-500'}>
                      {c.active ? 'Active' : 'Neutral'}
                    </span>
                  </div>
                  <p className="mt-1 leading-relaxed text-slate-600">{c.summary}</p>
                </div>
              ))}
            </div>
          )}
        </section>

        {/* Section III: Clinical Impression & Recommended Follow-Up */}
        <section className="border-b border-slate-200 px-8 py-6">
          <h3 className="mb-3 text-xs font-bold uppercase tracking-wider text-slate-500">
            III. Radiologic Impression &amp; Clinical Management Recommendations
          </h3>

          <div className="rounded-lg border-l-4 border-teal-700 bg-teal-50/60 p-4">
            <div className="text-lg font-bold text-slate-950">{guidance.headline}</div>
            <p className="mt-1.5 text-sm leading-relaxed text-slate-700">{guidance.plainSummary}</p>
          </div>

          <div className="mt-5">
            <h4 className="mb-2.5 text-sm font-bold text-slate-900">
              Recommended Next Steps for Multidisciplinary Review:
            </h4>
            <ol className="ml-5 list-decimal space-y-2 text-sm leading-relaxed text-slate-800">
              {guidance.recommendedActions.map((action, idx) => (
                <li key={idx}>{action}</li>
              ))}
            </ol>
          </div>
        </section>

        {/* Section IV: Supporting RAG Evidence & Technical Synthesis */}
        <section className="px-8 py-5">
          <button
            type="button"
            onClick={() => setShowCitations((prev) => !prev)}
            className="no-print flex w-full items-center justify-between rounded-lg border border-slate-300 bg-slate-100 px-4 py-3 text-left text-sm font-semibold text-slate-800 transition hover:bg-slate-200/70"
          >
            <span>
              IV. {showCitations ? 'Hide' : 'Expand'} Supporting RAG Citations &amp; Technical
              Narrative ({passages.length} retrieved sources — auto-included in PDF)
            </span>
            {showCitations ? (
              <ChevronUp className="h-4 w-4 shrink-0" />
            ) : (
              <ChevronDown className="h-4 w-4 shrink-0" />
            )}
          </button>

          <div className={`${showCitations ? 'block' : 'hidden'} print:block mt-4 space-y-4`}>
            <div className="rounded-lg border border-slate-200 bg-slate-50 p-4 text-xs leading-relaxed text-slate-700">
              <div className="mb-1 font-bold uppercase tracking-wider text-slate-600">
                Automated Multimodal Technical Narrative
              </div>
              {generatedReport}
            </div>

            {passages.length > 0 && (
              <div className="space-y-2.5">
                <div className="text-xs font-bold uppercase tracking-wider text-slate-500">
                  Cited Clinical &amp; WHO CNS5 Reference Passages
                </div>
                {passages.map((passage, index) => (
                  <blockquote
                    key={`${passage.documentName}-${index}`}
                    className="rounded-lg border border-slate-200 bg-white p-3.5 text-xs text-slate-700"
                  >
                    <p className="italic">“{passage.text}”</p>
                    <footer className="mt-2 flex items-center justify-between gap-2">
                      <span className="font-bold text-teal-800">{passage.documentName}</span>
                      <span className="rounded bg-slate-100 px-2 py-0.5 font-mono text-[11px] font-semibold text-slate-700">
                        TF-IDF Relevance: {(passage.score * 100).toFixed(0)}%
                      </span>
                    </footer>
                  </blockquote>
                ))}
              </div>
            )}
          </div>
        </section>

        {/* Institutional Footer & Disclaimer */}
        <footer className="flex flex-wrap items-center justify-between gap-3 border-t border-slate-300 bg-slate-100 px-8 py-4 text-xs text-slate-600">
          <div className="flex flex-wrap items-center gap-5">
            <span>
              Validation Benchmarks — CNN Test Acc:{' '}
              <strong className="text-slate-900">
                {testAccuracy !== null ? `${testAccuracy.toFixed(1)}%` : 'Active'}
              </strong>
            </span>
            <span>
              GraphSAGE Test Acc:{' '}
              <strong className="text-slate-900">
                {gnnAccuracy !== null ? `${gnnAccuracy.toFixed(1)}%` : 'Active'}
              </strong>
            </span>
          </div>
          <span className="inline-flex items-center gap-1.5 font-semibold text-slate-700">
            <ShieldAlert className="h-4 w-4 text-amber-700" />
            Academic research screening prototype · Not a standalone clinical diagnosis
          </span>
        </footer>
      </article>
    </div>
  )
}