export type TumorClass = 'Glioma' | 'Meningioma' | 'Pituitary' | 'Normal'

export interface CohortPatient {
  id: string
  age: number
  gender: 'Male' | 'Female'
  diagnosis: TumorClass
}

export interface GraphNode {
  id: string
  label: string
  class: TumorClass
  x?: number
  y?: number
}

export interface GraphLink {
  source: string
  target: string
}

export type DocumentKind = 'image' | 'pdf' | 'text' | 'docx' | 'legacy-doc' | 'unsupported'

export interface UploadedDocument {
  id: string
  name: string
  size: number
  mimeType: string
  kind: DocumentKind
  previewUrl?: string
  extractedText?: string
  pageCount?: number
  status: 'ready' | 'processing' | 'error'
  error?: string
}

export interface MRIScan {
  fileName: string
  size: number
  dataUrl: string
  width: number
  height: number
}

export interface BoundingBox {
  x: number
  y: number
  w: number
  h: number
}

export interface SegmentationResult {
  dataUrl: string
  lesionPixels: number
  lesionAreaPercent: number
  headAreaPercent: number
  meanLesionIntensity: number
  boundingBox: BoundingBox | null
  method: string
}

export interface VisionAnalysis {
  originalDataUrl: string
  width: number
  height: number
  segmentation: SegmentationResult
  computedAt: number
}

export interface ClassScore {
  label: TumorClass
  probability: number
}

export interface GradCamResult {
  dataUrl: string
  peak: { x: number; y: number }
  gridSize: number
}

export interface ClassificationResult {
  scores: ClassScore[]
  topLabel: TumorClass
  topProbability: number
  gradcam: GradCamResult
  inputSize: number
  inferenceMs: number
  modelBytes: number
  method: string
  /** 4 L2-normalised logits followed by the 4x8x8 L2-normalised Grad-CAM maps (260 values). */
  features: number[]
}

export interface GnnNeighbour {
  file: string
  label: TumorClass
  similarity: number
}

export interface GnnResult {
  label: TumorClass
  probability: number
  probabilities: ClassScore[]
  neighbours: GnnNeighbour[]
}

export interface PatientFormData {
  age: number
  gender: 'Male' | 'Female'
  sequences: string[]
  symptoms: string[]
  labs: {
    hb: string
    wbc: string
    platelets: string
    sodium: string
    crp: string
    prolactin: string
  }
  selectedPatientId: string | null
  hasUpload: boolean
  mriScan: MRIScan | null
  visionAnalysis: VisionAnalysis | null
  classification: ClassificationResult | null
  medicalHistory: UploadedDocument[]
  clinicalReports: UploadedDocument[]
}

export type WorkflowStep = 1 | 2 | 3 | 4

export type DocumentTarget = 'medicalHistory' | 'clinicalReports'
