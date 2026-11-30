import {
  Brain,
  CheckCircle2,
  FileText,
  FlaskConical,
  FolderOpen,
  HeartPulse,
  Layers,
  Loader2,
  Play,
  Sparkles,
  Trash2,
  UserRound,
} from 'lucide-react'
import { COHORT_PATIENTS, MRI_SEQUENCES, SYMPTOMS } from '../../data/mockData'
import { DOCUMENT_ACCEPT, MRI_ACCEPT, formatBytes } from '../../lib/documents'
import FileDropzone from '../upload/FileDropzone'
import DocumentList from '../upload/DocumentList'
import type { DocumentTarget, PatientFormData } from '../../types'

interface Step1Props {
  formData: PatientFormData
  onChange: (data: Partial<PatientFormData>) => void
  onAnalyze: () => void
  onMriFile: (file: File) => void
  onRemoveMri: () => void
  onLoadSampleScan: () => void
  onDocuments: (target: DocumentTarget, files: File[]) => void
  onRemoveDocument: (target: DocumentTarget, id: string) => void
  processingMri: boolean
  classifying: boolean
  processingDocs: boolean
  mriError: string | null
  classificationError: string | null
}

export default function Step1PatientIntake({
  formData,
  onChange,
  onAnalyze,
  onMriFile,
  onRemoveMri,
  onLoadSampleScan,
  onDocuments,
  onRemoveDocument,
  processingMri,
  classifying,
  processingDocs,
  mriError,
  classificationError,
}: Step1Props) {
  const toggleSymptom = (symptom: string) => {
    const symptoms = formData.symptoms.includes(symptom)
      ? formData.symptoms.filter((s) => s !== symptom)
      : [...formData.symptoms, symptom]
    onChange({ symptoms })
  }

  const toggleSequence = (seq: string) => {
    const sequences = formData.sequences.includes(seq)
      ? formData.sequences.filter((s) => s !== seq)
      : [...formData.sequences, seq]
    onChange({ sequences })
  }

  const autoFill = () => {
    onChange({
      age: 45,
      gender: 'Male',
      sequences: [...MRI_SEQUENCES],
      symptoms: ['Headache', 'Vision Change'],
      labs: { hb: '14.2', wbc: '7.5', platelets: '250', sodium: '140', crp: '2.1', prolactin: '12.5' },
      hasUpload: true,
      selectedPatientId: null,
    })
    onLoadSampleScan()
  }

  const handleDemoSelect = (patientId: string) => {
    if (!patientId) {
      onChange({ selectedPatientId: null })
      return
    }
    const patient = COHORT_PATIENTS.find((p) => p.id === patientId)
    if (patient) {
      onChange({
        selectedPatientId: patient.id,
        hasUpload: false,
        age: patient.age,
        gender: patient.gender,
      })
    }
  }

  const ready = Boolean(formData.mriScan) || Boolean(formData.selectedPatientId)
  const activeSequence = formData.sequences[0] ?? 'T1'

  return (
    <div className="w-full space-y-5 px-7 pb-10">
      {/* Top Quick-Action Strip */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-300 bg-[#f9fbfd] px-5 py-3.5 shadow-2xs">
        <p className="text-sm text-slate-600">
          Enter patient profile, symptoms, and optional lab biomarkers on the left, then attach the brain MRI scan and records on the right.
        </p>

        <div className="flex flex-wrap items-center gap-2.5">
          <select
            aria-label="Select a demo record"
            className="input-field w-64 text-sm"
            value={formData.selectedPatientId ?? ''}
            onChange={(e) => handleDemoSelect(e.target.value)}
          >
            <option value="">Load synthetic preset…</option>
            {COHORT_PATIENTS.slice(0, 25).map((patient) => (
              <option key={patient.id} value={patient.id}>
                {patient.id} — {patient.diagnosis} ({patient.age}y, {patient.gender})
              </option>
            ))}
          </select>

          <button
            type="button"
            onClick={autoFill}
            className="flex items-center gap-1.5 rounded-lg border border-teal-700/30 bg-teal-50 px-4 py-2.5 text-sm font-semibold text-teal-900 transition hover:bg-teal-100"
          >
            <Sparkles className="h-4 w-4" />
            Auto-Fill Sample
          </button>
        </div>
      </div>

      {/* Balanced Two-Column Clinical Intake */}
      <div className="grid grid-cols-1 items-stretch gap-6 lg:grid-cols-12">
        {/* LEFT COLUMN (5 cols): Patient Demographics + Presenting Symptoms + Lab Biomarkers */}
        <div className="flex flex-col justify-between space-y-5 lg:col-span-5">
          {/* Card 1: Patient Information (Age & Gender only) */}
          <div className="card">
            <div className="card-header">
              <div className="flex items-center gap-2.5">
                <UserRound className="h-5 w-5 text-teal-700" />
                <h3 className="text-lg font-bold text-slate-900">Patient Information</h3>
              </div>
            </div>

            <div className="grid grid-cols-2 gap-4 p-5">
              <div>
                <label className="mb-1.5 block text-sm font-semibold text-slate-700">
                  Age (Years) <span className="text-red-600">*</span>
                </label>
                <input
                  type="number"
                  className="input-field"
                  value={formData.age}
                  onChange={(e) => onChange({ age: Number(e.target.value) })}
                />
              </div>
              <div>
                <label className="mb-1.5 block text-sm font-semibold text-slate-700">
                  Biological Sex <span className="text-red-600">*</span>
                </label>
                <select
                  className="input-field"
                  value={formData.gender}
                  onChange={(e) => onChange({ gender: e.target.value as 'Male' | 'Female' })}
                >
                  <option value="Male">Male</option>
                  <option value="Female">Female</option>
                </select>
              </div>
            </div>
          </div>

          {/* Card 2: Presenting Symptoms */}
          <div className="card">
            <div className="card-header">
              <div className="flex items-center gap-2.5">
                <HeartPulse className="h-5 w-5 text-teal-700" />
                <h3 className="text-lg font-bold text-slate-900">Presenting Symptoms</h3>
              </div>
              <span className="text-xs font-medium text-slate-500">
                {formData.symptoms.length} selected
              </span>
            </div>

            <div className="grid grid-cols-2 gap-2.5 p-5">
              {SYMPTOMS.map((symptom) => {
                const checked = formData.symptoms.includes(symptom)
                return (
                  <button
                    key={symptom}
                    type="button"
                    onClick={() => toggleSymptom(symptom)}
                    className={`symptom-btn flex items-center gap-2.5 ${checked ? 'symptom-btn-active' : ''
                      }`}
                  >
                    <span
                      className={`flex h-4 w-4 shrink-0 items-center justify-center rounded border text-xs ${checked
                          ? 'border-teal-700 bg-teal-700 text-white'
                          : 'border-slate-400 bg-white'
                        }`}
                    >
                      {checked ? '✓' : ''}
                    </span>
                    <span className="truncate">{symptom}</span>
                  </button>
                )
              })}
            </div>
          </div>

          {/* Card 3: Laboratory Biomarkers (Expanded for Balanced Column Height & Multimodal Fusion) */}
          <div className="card flex-1">
            <div className="card-header">
              <div className="flex items-center gap-2.5">
                <FlaskConical className="h-5 w-5 text-teal-700" />
                <h3 className="text-lg font-bold text-slate-900">Laboratory Panel</h3>
              </div>
              <span className="text-xs text-slate-500">Optional · Fused into posterior</span>
            </div>

            <div className="grid grid-cols-2 gap-3.5 p-5 sm:grid-cols-3">
              {([
                ['hb', 'Hb (g/dL)', '14.2'],
                ['wbc', 'WBC (10⁹/L)', '7.5'],
                ['platelets', 'Platelets (10⁹/L)', '250'],
                ['sodium', 'Sodium (mmol/L)', '140'],
                ['crp', 'CRP (mg/L)', '2.1'],
                ['prolactin', 'Prolactin (ng/mL)', '12.5'],
              ] as const).map(([key, label, placeholder]) => (
                <div key={key}>
                  <label className="mb-1 block text-xs font-semibold text-slate-700">{label}</label>
                  <input
                    type="text"
                    placeholder={placeholder}
                    className="input-field"
                    value={formData.labs[key]}
                    onChange={(e) => onChange({ labs: { ...formData.labs, [key]: e.target.value } })}
                  />
                </div>
              ))}
            </div>
          </div>
        </div>

        {/* RIGHT COLUMN (7 cols): Side-by-Side Brain MRI Scan + Supporting Documents + CTA */}
        <div className="flex flex-col justify-between space-y-5 lg:col-span-7">
          {/* Brain MRI Scan Card */}
          <div className="card">
            <div className="card-header">
              <div className="flex items-center gap-2.5">
                <Layers className="h-5 w-5 text-teal-700" />
                <h3 className="text-lg font-bold text-slate-900">Brain MRI Scan</h3>
              </div>

              <div className="flex items-center gap-2">
                <span className="text-xs font-semibold text-slate-600">Primary Sequence:</span>
                <select
                  aria-label="Primary MRI Sequence"
                  value={activeSequence}
                  onChange={(e) => {
                    const selected = e.target.value
                    const rest = formData.sequences.filter((s) => s !== selected)
                    onChange({ sequences: [selected, ...rest] })
                  }}
                  className="rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-semibold text-slate-800 outline-none focus:border-teal-700"
                >
                  {MRI_SEQUENCES.map((seq) => (
                    <option key={seq} value={seq}>
                      {seq}
                    </option>
                  ))}
                </select>
              </div>
            </div>

            <div className="p-5">
              <div className="grid grid-cols-1 items-stretch gap-5 sm:grid-cols-2">
                {/* Left Half: Drag & Drop Upload Box */}
                <div className="flex flex-col justify-center">
                  <FileDropzone
                    label={processingMri ? 'Analysing scan…' : 'Drag & drop MRI image here'}
                    hint="PNG, JPG, WEBP, BMP or TIFF • Local browser inference"
                    accept={MRI_ACCEPT}
                    icon={Brain}
                    onFiles={(files) => {
                      if (files[0]) onMriFile(files[0])
                    }}
                  />
                </div>

                {/* Right Half: Enlarged High-Contrast MRI Preview */}
                <div className="flex flex-col justify-between rounded-xl border border-slate-300 bg-[#edf2f7] p-4">
                  {formData.mriScan ? (
                    <>
                      <div className="flex aspect-square max-h-72 w-full items-center justify-center overflow-hidden rounded-lg bg-slate-950">
                        <img
                          src={formData.mriScan.dataUrl}
                          alt="Uploaded MRI preview"
                          className="h-full w-full object-contain"
                        />
                      </div>

                      <div className="mt-3 flex items-start justify-between gap-2">
                        <div className="min-w-0">
                          <p className="flex items-center gap-1.5 text-xs font-bold text-emerald-700">
                            <CheckCircle2 className="h-3.5 w-3.5 shrink-0" />
                            MRI uploaded successfully
                          </p>
                          <p
                            className="mt-0.5 truncate text-xs font-semibold text-slate-800"
                            title={formData.mriScan.fileName}
                          >
                            {formData.mriScan.fileName}
                          </p>
                          <p className="text-[11px] text-slate-500">
                            {formData.mriScan.width} × {formData.mriScan.height} px •{' '}
                            {formatBytes(formData.mriScan.size)}
                          </p>
                        </div>

                        <button
                          type="button"
                          onClick={onRemoveMri}
                          title="Remove scan"
                          className="shrink-0 rounded-lg border border-slate-300 bg-white p-2 text-slate-600 transition hover:border-red-300 hover:text-red-600"
                        >
                          <Trash2 className="h-4 w-4" />
                        </button>
                      </div>
                    </>
                  ) : (
                    <div className="flex h-full min-h-[250px] flex-col items-center justify-center rounded-lg border border-dashed border-slate-300 bg-slate-100/80 p-4 text-center">
                      <Brain className="h-9 w-9 text-slate-400" />
                      <p className="mt-2 text-sm font-medium text-slate-600">No MRI slice preview</p>
                      <p className="mt-0.5 text-xs text-slate-400">
                        Upload a scan or click Auto-Fill Sample
                      </p>
                    </div>
                  )}
                </div>
              </div>

              {/* Multi-sequence pill toggles + Inference Status */}
              <div className="mt-4 flex flex-wrap items-center justify-between gap-3 border-t border-slate-200 pt-3.5">
                <div className="flex flex-wrap items-center gap-1.5">
                  <span className="mr-1 text-xs font-semibold text-slate-600">Available Sequences:</span>
                  {MRI_SEQUENCES.map((seq) => (
                    <button
                      key={seq}
                      type="button"
                      onClick={() => toggleSequence(seq)}
                      className={`rounded-md px-2.5 py-1 text-xs font-semibold transition ${formData.sequences.includes(seq)
                          ? 'bg-teal-100 text-teal-900 ring-1 ring-teal-300'
                          : 'bg-slate-200/80 text-slate-600 hover:text-slate-900'
                        }`}
                    >
                      {seq}
                    </button>
                  ))}
                </div>

                {processingMri && (
                  <span className="flex items-center gap-1.5 text-xs font-semibold text-teal-700">
                    <Loader2 className="h-3.5 w-3.5 animate-spin" /> Preprocessing…
                  </span>
                )}
                {classifying && (
                  <span className="flex items-center gap-1.5 text-xs font-semibold text-teal-700">
                    <Loader2 className="h-3.5 w-3.5 animate-spin" /> Running CNN…
                  </span>
                )}
                {formData.classification && !classifying && (
                  <span className="rounded-md bg-teal-100 px-3 py-1 text-xs font-semibold text-teal-950">
                    CNN Screen: {formData.classification.topLabel} (
                    {(formData.classification.topProbability * 100).toFixed(1)}%)
                  </span>
                )}
              </div>

              {mriError && (
                <p className="mt-3 rounded-lg border border-red-200 bg-red-50 px-3.5 py-2 text-xs text-red-800">
                  {mriError}
                </p>
              )}
              {classificationError && (
                <p className="mt-3 rounded-lg border border-amber-200 bg-amber-50 px-3.5 py-2 text-xs text-amber-900">
                  Classifier unavailable: {classificationError}
                </p>
              )}
            </div>
          </div>

          {/* Supporting Documents Card */}
          <div className="card">
            <div className="card-header">
              <div className="flex items-center gap-2">
                <FolderOpen className="h-5 w-5 text-teal-700" />
                <h3 className="text-lg font-bold text-slate-900">
                  Supporting Clinical Records{' '}
                  <span className="text-xs font-normal text-slate-500">(Optional)</span>
                </h3>
              </div>
              {processingDocs && (
                <span className="flex items-center gap-1.5 text-xs text-teal-700">
                  <Loader2 className="h-3.5 w-3.5 animate-spin" /> Parsing…
                </span>
              )}
            </div>

            <div className="grid grid-cols-1 gap-4 p-5 sm:grid-cols-2">
              <div className="space-y-2">
                <FileDropzone
                  label="Medical History"
                  hint="PDF, DOCX, TXT"
                  accept={DOCUMENT_ACCEPT}
                  icon={FileText}
                  multiple
                  onFiles={(files) => onDocuments('medicalHistory', files)}
                />
                {formData.medicalHistory.length > 0 && (
                  <DocumentList
                    documents={formData.medicalHistory}
                    onRemove={(id) => onRemoveDocument('medicalHistory', id)}
                    emptyLabel=""
                  />
                )}
              </div>

              <div className="space-y-2">
                <FileDropzone
                  label="Radiology / Clinical Report"
                  hint="PDF, DOCX, TXT"
                  accept={DOCUMENT_ACCEPT}
                  icon={FileText}
                  multiple
                  onFiles={(files) => onDocuments('clinicalReports', files)}
                />
                {formData.clinicalReports.length > 0 && (
                  <DocumentList
                    documents={formData.clinicalReports}
                    onRemove={(id) => onRemoveDocument('clinicalReports', id)}
                    emptyLabel=""
                  />
                )}
              </div>
            </div>
          </div>

          {/* Right-Aligned Primary CTA Button */}
          <div className="flex justify-end pt-1">
            <button
              type="button"
              onClick={onAnalyze}
              disabled={!ready || processingMri}
              className="flex items-center justify-center gap-2.5 rounded-lg bg-gradient-to-r from-cyan-500 to-blue-500 px-8 py-3.5 text-base font-semibold text-white shadow-sm transition disabled:cursor-not-allowed disabled:opacity-45"
            >
              <Play className="h-4 w-4 fill-current" />
              Run Diagnostic Pipeline →
            </button>
          </div>
        </div>
      </div>
    </div>
  )
}