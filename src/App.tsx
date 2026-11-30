import { useState } from 'react'
import {
  Activity,
  Brain,
  CheckCircle2,
  ClipboardPlus,
  FileSpreadsheet,
  Network,
  RotateCcw,
  ScanEye,
  ShieldCheck,
} from 'lucide-react'
import StepTabs from './components/layout/StepTabs'
import Step1PatientIntake from './components/steps/Step1PatientIntake'
import Step2VisionAnalysis from './components/steps/Step2VisionAnalysis'
import Step3GNNNetwork from './components/steps/Step3GNNNetwork'
import Step4RAGReport from './components/steps/Step4RAGReport'
import { MRI_SEQUENCES } from './data/mockData'
import { processDocument } from './lib/documents'
import { analyzeScan, createSampleScanDataUrl, fileToDataUrl, loadImage } from './lib/imageProcessing'
import type { DocumentTarget, PatientFormData, WorkflowStep } from './types'

const SAMPLE_SCAN_NAME = 'synthetic_sample_axial_slice.png'

const defaultFormData: PatientFormData = {
  age: 45,
  gender: 'Male',
  sequences: [...MRI_SEQUENCES],
  symptoms: [],
  labs: { hb: '', wbc: '', platelets: '', sodium: '', crp: '', prolactin: '' },
  selectedPatientId: null,
  hasUpload: false,
  mriScan: null,
  visionAnalysis: null,
  classification: null,
  medicalHistory: [],
  clinicalReports: [],
}

export default function App() {
  const [activeStep, setActiveStep] = useState<WorkflowStep>(1)
  const [maxUnlockedStep, setMaxUnlockedStep] = useState<WorkflowStep>(1)
  const [formData, setFormData] = useState<PatientFormData>(defaultFormData)
  const [analyzing, setAnalyzing] = useState(false)
  const [processingMri, setProcessingMri] = useState(false)
  const [classifying, setClassifying] = useState(false)
  const [processingDocs, setProcessingDocs] = useState(false)
  const [mriError, setMriError] = useState<string | null>(null)
  const [classificationError, setClassificationError] = useState<string | null>(null)

  const updateForm = (partial: Partial<PatientFormData>) => {
    setFormData((prev) => ({ ...prev, ...partial }))
  }

  const applyScan = async (dataUrl: string, fileName: string, size: number) => {
    setProcessingMri(true)
    setMriError(null)
    setClassificationError(null)
    try {
      const [img, visionAnalysis] = await Promise.all([loadImage(dataUrl), analyzeScan(dataUrl)])
      setFormData((prev) => ({
        ...prev,
        mriScan: {
          fileName,
          size,
          dataUrl,
          width: img.naturalWidth,
          height: img.naturalHeight,
        },
        visionAnalysis,
        classification: null,
        hasUpload: true,
        selectedPatientId: null,
      }))
      setProcessingMri(false)

      setClassifying(true)
      try {
        const { classifyScan } = await import('./lib/classifier')
        const classification = await classifyScan(dataUrl)
        setFormData((prev) => ({ ...prev, classification }))
      } catch (error) {
        setClassificationError(
          error instanceof Error ? error.message : 'The classifier could not be run.',
        )
      } finally {
        setClassifying(false)
      }
    } catch (error) {
      setMriError(error instanceof Error ? error.message : 'The scan could not be analysed.')
    } finally {
      setProcessingMri(false)
    }
  }

  const handleMriFile = async (file: File) => {
    setMriError(null)
    try {
      const dataUrl = await fileToDataUrl(file)
      await applyScan(dataUrl, file.name, file.size)
    } catch (error) {
      setMriError(error instanceof Error ? error.message : 'The file could not be read.')
    }
  }

  const handleLoadSampleScan = () => {
    const dataUrl = createSampleScanDataUrl()
    const approxBytes = Math.round((dataUrl.length - dataUrl.indexOf(',') - 1) * 0.75)
    void applyScan(dataUrl, SAMPLE_SCAN_NAME, approxBytes)
  }

  const handleRemoveMri = () => {
    setFormData((prev) => ({
      ...prev,
      mriScan: null,
      visionAnalysis: null,
      classification: null,
      hasUpload: false,
    }))
    setClassificationError(null)
  }

  const handleDocuments = async (target: DocumentTarget, files: File[]) => {
    setProcessingDocs(true)
    try {
      const processed = await Promise.all(files.map((file) => processDocument(file)))
      setFormData((prev) =>
        target === 'medicalHistory'
          ? { ...prev, medicalHistory: [...prev.medicalHistory, ...processed] }
          : { ...prev, clinicalReports: [...prev.clinicalReports, ...processed] },
      )
    } finally {
      setProcessingDocs(false)
    }
  }

  const handleRemoveDocument = (target: DocumentTarget, id: string) => {
    setFormData((prev) =>
      target === 'medicalHistory'
        ? { ...prev, medicalHistory: prev.medicalHistory.filter((doc) => doc.id !== id) }
        : { ...prev, clinicalReports: prev.clinicalReports.filter((doc) => doc.id !== id) },
    )
  }

  const handleAnalyze = () => {
    setAnalyzing(true)
    setMaxUnlockedStep(4)
    setTimeout(() => {
      setAnalyzing(false)
      setActiveStep(2)
    }, 900)
  }

  const handleResetNewAnalysis = () => {
    setFormData(defaultFormData)
    setActiveStep(1)
    setMaxUnlockedStep(1)
    setMriError(null)
    setClassificationError(null)
  }

  const sidebarSteps: { step: WorkflowStep; label: string; sub: string; icon: typeof ClipboardPlus }[] = [
    { step: 1, label: 'Patient & Scan Intake', sub: 'Clinical inputs & MRI', icon: ClipboardPlus },
    { step: 2, label: 'Vision & Grad-CAM', sub: 'Masking & CNN screen', icon: ScanEye },
    { step: 3, label: 'GraphSAGE & Fusion', sub: 'Multimodal calibration', icon: Network },
    { step: 4, label: 'Clinical Report', sub: 'WHO CNS5 synthesis', icon: FileSpreadsheet },
  ]

  const totalDocs = formData.medicalHistory.length + formData.clinicalReports.length

  return (
    <div className="flex min-h-screen text-slate-900">
      {/* Wide, Balanced Clinical Slate-Teal Sidebar (w-72) */}
      <aside className="no-print sticky top-0 hidden h-screen w-[304px] shrink-0 flex-col justify-between border-r border-slate-700/60 bg-[#2a3642] text-slate-100 lg:flex">
        <div className="flex flex-col">
          {/* Workstation Title */}
          <div className="flex items-center gap-3.5 border-b border-teal-950/80 px-6 py-5">
            <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-lg bg-teal-600 text-white shadow-sm">
              <Brain className="h-5 w-5" />
            </div>
            <div>
              <div className="text-base font-bold tracking-tight text-white">NeuroOncology</div>
              <div className="text-xs text-teal-300/80">Multimodal MRI Workstation</div>
            </div>
          </div>

          {/* Working Diagnostic Stage Navigation */}
          <nav className="space-y-1.5 px-4 py-5" aria-label="Diagnostic Stages">
            <div className="px-2 pb-1 text-[11px] font-semibold uppercase tracking-wider text-slate-400">
              Diagnostic Stages
            </div>
            {sidebarSteps.map(({ step, label, sub, icon: Icon }) => {
              const isSelected = activeStep === step
              const isUnlocked = step <= maxUnlockedStep

              return (
                <button
                  key={step}
                  type="button"
                  disabled={!isUnlocked}
                  onClick={() => isUnlocked && setActiveStep(step)}
                  className={`flex w-full items-center gap-3 rounded-lg px-3.5 py-3 text-left transition ${isSelected
                    ? 'bg-teal-600 text-white shadow-sm'
                    : isUnlocked
                      ? 'text-slate-200 hover:bg-white/10'
                      : 'cursor-not-allowed text-slate-500 opacity-60'
                    }`}
                >
                  <Icon className={`h-4 w-4 shrink-0 ${isSelected ? 'text-white' : 'text-teal-400'}`} />
                  <div className="min-w-0 flex-1">
                    <div className="truncate text-sm font-semibold">{label}</div>
                    <div className={`truncate text-xs ${isSelected ? 'text-teal-100' : 'text-slate-400'}`}>
                      {sub}
                    </div>
                  </div>
                </button>
              )
            })}

            <div className="pt-2">
              <button
                type="button"
                onClick={handleResetNewAnalysis}
                className="flex w-full items-center justify-center gap-2 rounded-lg border border-teal-800/70 bg-teal-950/50 px-3.5 py-2.5 text-sm font-medium text-teal-200 transition hover:bg-teal-900/60 hover:text-white"
              >
                <RotateCcw className="h-4 w-4" />
                Reset / New Case
              </button>
            </div>
          </nav>
        </div>

        {/* Middle & Bottom Live Case Telemetry (Eliminates Empty Space Naturally) */}
        <div className="space-y-3.5 border-t border-teal-950/80 p-4">
          {/* Active Case Summary */}
          <div className="rounded-lg border border-slate-700/60 bg-slate-900/60 p-3.5">
            <div className="flex items-center justify-between text-xs font-semibold uppercase tracking-wider text-slate-400">
              <span>Current Case Profile</span>
              <span className="text-teal-400">
                {formData.mriScan ? 'Scan Loaded' : 'No Scan'}
              </span>
            </div>

            <div className="mt-2.5 space-y-2 text-xs text-slate-300">
              <div className="flex justify-between">
                <span className="text-slate-400">Demographics:</span>
                <span className="font-semibold text-white">
                  {formData.age} yrs · {formData.gender}
                </span>
              </div>
              <div className="flex justify-between">
                <span className="text-slate-400">Symptoms Selected:</span>
                <span className="font-semibold text-white">{formData.symptoms.length}</span>
              </div>
              <div className="flex justify-between">
                <span className="text-slate-400">Attached Records:</span>
                <span className="font-semibold text-white">{totalDocs} file(s)</span>
              </div>
              <div className="flex justify-between">
                <span className="text-slate-400">Initial CNN Screen:</span>
                <span className="font-semibold text-teal-300">
                  {formData.classification
                    ? `${formData.classification.topLabel} (${(formData.classification.topProbability * 100).toFixed(0)}%)`
                    : 'Pending'}
                </span>
              </div>
            </div>
          </div>

          {/* Pipeline Runtime Status */}
          <div className="rounded-lg border border-slate-700/60 bg-slate-900/75 p-3.5 text-xs">
            <div className="flex items-center gap-1.5 font-semibold text-slate-200">
              <ShieldCheck className="h-4 w-4 text-emerald-400" />
              <span>Client-Side Pipeline Ready</span>
            </div>
            <div className="mt-2 space-y-1.5 text-slate-400">
              <div className="flex items-center justify-between">
                <span>ONNX Vision CNN</span>
                <span className="flex items-center gap-1 text-emerald-400">
                  <CheckCircle2 className="h-3 w-3" /> Active
                </span>
              </div>
              <div className="flex items-center justify-between">
                <span>GraphSAGE (k=5)</span>
                <span className="flex items-center gap-1 text-emerald-400">
                  <CheckCircle2 className="h-3 w-3" /> Active
                </span>
              </div>
              <div className="flex items-center justify-between">
                <span>Multimodal Logit Fusion</span>
                <span className="flex items-center gap-1 text-emerald-400">
                  <Activity className="h-3 w-3" /> 3 Streams
                </span>
              </div>
            </div>
          </div>
        </div>
      </aside>

      {/* Main Clinical Content Area */}
      <div className="flex min-w-0 flex-1 flex-col">
        {/* Clean Top Header + 4 Separate Box Step Cards */}
        <header className="no-print border-b border-slate-300 bg-[#f4f6f9]">
          <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-300/70 px-7 py-4">
            <div>
              <h1 className="text-xl font-bold tracking-tight text-slate-900">
                Neuro-Oncology AI Diagnostic Suite
              </h1>
              <p className="mt-0.5 text-xs text-slate-600">
                Multimodal Brain MRI Screening · CNN Vision · GraphSAGE · Clinical Evidence Synthesis
              </p>
            </div>

            <div className="flex items-center gap-2.5">
              <span className="rounded-md border border-teal-700/25 bg-teal-50 px-3 py-1.5 text-xs font-semibold text-teal-900">
                Zero-Server Local Execution
              </span>
            </div>
          </div>

          <StepTabs
            activeStep={activeStep}
            onStepChange={setActiveStep}
            maxUnlockedStep={maxUnlockedStep}
          />
        </header>

        {/* Analysis overlay */}
        {analyzing && (
          <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/50 backdrop-blur-xs">
            <div className="rounded-xl border border-slate-200 bg-white px-8 py-6 text-center shadow-xl">
              <div className="mx-auto mb-3 h-10 w-10 animate-spin rounded-full border-2 border-teal-700 border-t-transparent" />
              <p className="text-base font-semibold text-slate-900">
                Running Multimodal Diagnostic Pipeline…
              </p>
              <p className="mt-1 text-xs text-slate-500">
                CNN classification · Grad-CAM · GraphSAGE fusion · clinical report assembly
              </p>
            </div>
          </div>
        )}

        {/* Step content */}
        <main className="flex-1 pt-6">
          {activeStep === 1 && (
            <Step1PatientIntake
              formData={formData}
              onChange={updateForm}
              onAnalyze={handleAnalyze}
              onMriFile={handleMriFile}
              onRemoveMri={handleRemoveMri}
              onLoadSampleScan={handleLoadSampleScan}
              onDocuments={handleDocuments}
              onRemoveDocument={handleRemoveDocument}
              processingMri={processingMri}
              classifying={classifying}
              processingDocs={processingDocs}
              mriError={mriError}
              classificationError={classificationError}
            />
          )}
          {activeStep === 2 && (
            <Step2VisionAnalysis
              analysis={formData.visionAnalysis}
              fileName={formData.mriScan?.fileName ?? null}
              classification={formData.classification}
              classifying={classifying}
              classificationError={classificationError}
            />
          )}
          {activeStep === 3 && (
            <Step3GNNNetwork classification={formData.classification} formData={formData} />
          )}
          {activeStep === 4 && <Step4RAGReport formData={formData} />}
        </main>
      </div>
    </div>
  )
}