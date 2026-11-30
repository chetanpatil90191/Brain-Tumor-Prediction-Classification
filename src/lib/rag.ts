import type {
  ClassificationResult,
  GnnResult,
  PatientFormData,
  TumorClass,
  UploadedDocument,
  VisionAnalysis,
} from '../types'

export interface RetrievedPassage {
  documentName: string
  text: string
  score: number
}

export interface ClinicalGuidance {
  headline: string
  plainSummary: string
  recommendedActions: string[]
}

interface CorpusChunk {
  documentName: string
  text: string
  priorityBoost: number
}

const CLASS_QUERIES: Record<TumorClass, string> = {
  Glioma:
    'glioma glioblastoma astrocytoma oligodendroglioma intra-axial infiltrative T1-CE ring enhancement FLAIR peritumoral edema IDH1 IDH2 MGMT',
  Meningioma:
    'meningioma extra-axial dural tail arachnoid cap cell homogeneous contrast enhancement CSF cleft WHO CNS5 Grade 1 Grade 2 NF2',
  Pituitary:
    'pituitary adenoma neuroendocrine PitNET sella turcica sellar suprasellar optic chiasm dynamic T1-CE prolactin endocrine visual field',
  Normal:
    'normal unremarkable brain parenchyma no focal intracranial mass lesion midline shift ventricular compression negative screening',
}

const WHO_CNS_CORPUS: { documentName: string; text: string }[] = [
  {
    documentName: 'WHO CNS5 Classification — Adult Diffuse Gliomas',
    text: 'Under WHO CNS5 (5th edition), adult-type diffuse gliomas are classified using integrated histological and molecular criteria (Arabic grades 2, 3, or 4), including Astrocytoma (IDH-mutant), Oligodendroglioma (IDH-mutant, 1p/19q-codeleted), and Glioblastoma (IDH-wildtype, Grade 4). On MRI, high-grade gliomas typically present as intra-axial lesions with irregular peripheral ring enhancement on T1-CE, central necrosis, and surrounding T2/FLAIR vasogenic edema.',
  },
  {
    documentName: 'Neuroradiology Protocol — Suspected Intra-Axial Glioma',
    text: 'When screening suggests an intra-axial glioma, standard diagnostic workup includes multi-planar contrast-enhanced MRI, diffusion-weighted imaging (DWI/ADC) to assess cellularity, perfusion MRI (rCBV), and MR spectroscopy (elevated choline/NAA peak). Neurosurgical and neuro-oncology consultation is indicated for tissue diagnosis and molecular profiling (IDH1/2, ATRX, MGMT promoter methylation).',
  },
  {
    documentName: 'WHO CNS5 Classification — Meningiomas',
    text: 'Meningiomas originate from arachnoid cap cells and represent the most common primary extra-axial intracranial neoplasms, graded as CNS WHO Grade 1, 2 (atypical), or 3 (anaplastic) with frequent NF2, TRAF7, or AKT1 alterations. Characteristic MRI findings include a well-circumscribed, broad-based dural attachment, homogeneous contrast enhancement on T1-CE, a tapering dural tail sign, and an intervening CSF vascular cleft.',
  },
  {
    documentName: 'Neuroradiology Protocol — Extra-Axial Dural Masses',
    text: 'Clinical management of suspected meningioma depends on tumor volume, mass effect on adjacent cortex, peritumoral edema, and involvement of dural venous sinuses or cranial nerves. Asymptomatic small WHO Grade 1-appearing lesions often undergo serial MRI surveillance, whereas symptomatic or progressive lesions are evaluated for microsurgical resection or stereotactic radiosurgery.',
  },
  {
    documentName: 'WHO CNS5 Classification — Sellar & Pituitary Tumors',
    text: 'Pituitary neuroendocrine tumors (PitNETs / pituitary adenomas) arise from anterior pituitary cells within the sella turcica. On dedicated thin-slice dynamic T1-CE MRI, microadenomas (<10 mm) typically appear as delayed-enhancing hypointense foci within the normal gland, while macroadenomas (>10 mm) frequently extend superiorly into the suprasellar cistern with potential compression of the optic chiasm.',
  },
  {
    documentName: 'Endocrine & Ophthalmologic Workup — Sellar Lesions',
    text: 'Suspected pituitary lesions require correlation with a complete anterior pituitary hormone panel (prolactin, IGF-1, morning cortisol, ACTH, TSH, free T4, LH/FSH) to differentiate functioning vs. non-functioning adenomas, alongside automated visual field perimetry to evaluate for bitemporal hemianopsia.',
  },
  {
    documentName: 'Neuroradiology Reference — Unremarkable Brain MRI Screening',
    text: 'An unremarkable 2D axial/coronal/sagittal brain MRI slice demonstrates normal gray-white matter differentiation, symmetric ventricular caliber, midline septum pellucidum, and absence of focal intra-axial or extra-axial mass effect or abnormal parenchymal signal.',
  },
  {
    documentName: 'Clinical Governance — 2D Slice Screening Limitations',
    text: 'A normal classification on a single 2D MRI slice rules out gross mass effect within that plane only; it does not exclude small lesions on adjacent slices, non-neoplastic vascular or demyelinating pathology, or cranial nerve lesions. Full 3D volumetric review by a qualified radiologist remains mandatory.',
  },
]

const MAX_PASSAGE_LENGTH = 520
const MAX_RESULTS = 3

function tokenize(text: string): string[] {
  return text
    .toLowerCase()
    .replace(/[^a-z0-9-]+/g, ' ')
    .split(/\s+/)
    .filter((w) => w.length > 2)
}

function splitLongText(text: string): string[] {
  const chunks: string[] = []
  let remaining = text
  while (remaining.length > MAX_PASSAGE_LENGTH) {
    let splitAt = remaining.lastIndexOf(' ', MAX_PASSAGE_LENGTH)
    if (splitAt <= 0) splitAt = MAX_PASSAGE_LENGTH
    chunks.push(remaining.slice(0, splitAt).trim())
    remaining = remaining.slice(splitAt).trim()
  }
  if (remaining) chunks.push(remaining)
  return chunks
}

function makePassages(text: string): string[] {
  const sentences = text.replace(/\s+/g, ' ').match(/[^.!?]+[.!?]?/g) ?? []
  const passages: string[] = []
  let current = ''
  for (const sentence of sentences) {
    for (const chunk of splitLongText(sentence.trim())) {
      if (!chunk) continue
      if (current && current.length + chunk.length + 1 > MAX_PASSAGE_LENGTH) {
        passages.push(current)
        current = ''
      }
      current = current ? `${current} ${chunk}` : chunk
    }
  }
  if (current) passages.push(current)
  return passages
}

export function retrieveEvidence(
  documents: UploadedDocument[],
  tumorClass: TumorClass,
  symptoms: string[] = [],
): RetrievedPassage[] {
  const chunks: CorpusChunk[] = []

  for (const doc of documents) {
    if (doc.status !== 'ready' || !doc.extractedText?.trim()) continue
    for (const text of makePassages(doc.extractedText)) {
      chunks.push({
        documentName: `Patient Record: ${doc.name}`,
        text,
        priorityBoost: 1.35,
      })
    }
  }

  for (const ref of WHO_CNS_CORPUS) {
    chunks.push({
      documentName: ref.documentName,
      text: ref.text,
      priorityBoost: 1.0,
    })
  }

  const queryText = `${CLASS_QUERIES[tumorClass]} ${symptoms.join(' ')}`
  const queryTokens = tokenize(queryText)
  const docTokensList = chunks.map((c) => tokenize(c.text))
  const N = chunks.length

  const df = new Map<string, number>()
  for (const tokens of docTokensList) {
    for (const uniqueTok of new Set(tokens)) {
      df.set(uniqueTok, (df.get(uniqueTok) ?? 0) + 1)
    }
  }
  const idf = (term: string) => Math.log((N + 1) / ((df.get(term) ?? 0) + 1)) + 1

  const qTf = new Map<string, number>()
  for (const t of queryTokens) qTf.set(t, (qTf.get(t) ?? 0) + 1)
  const qVec = new Map<string, number>()
  let qNormSq = 0
  for (const [t, count] of qTf) {
    const w = (1 + Math.log(count)) * idf(t)
    qVec.set(t, w)
    qNormSq += w * w
  }
  const qNorm = Math.sqrt(qNormSq) + 1e-9

  const scored: RetrievedPassage[] = chunks.map((chunk, idx) => {
    const tokens = docTokensList[idx]
    const dTf = new Map<string, number>()
    for (const t of tokens) dTf.set(t, (dTf.get(t) ?? 0) + 1)

    let dot = 0
    let dNormSq = 0
    for (const [t, count] of dTf) {
      const w = (1 + Math.log(count)) * idf(t)
      dNormSq += w * w
      const qw = qVec.get(t)
      if (qw !== undefined) dot += qw * w
    }
    const cosine = dot / (qNorm * (Math.sqrt(dNormSq) + 1e-9))
    return {
      documentName: chunk.documentName,
      text: chunk.text,
      score: cosine * chunk.priorityBoost,
    }
  })

  const seen = new Set<string>()
  return scored
    .filter((s) => s.score > 0.02)
    .sort((a, b) => b.score - a.score)
    .filter((s) => {
      const key = s.text.trim().toLowerCase()
      if (seen.has(key)) return false
      seen.add(key)
      return true
    })
    .slice(0, MAX_RESULTS)
}

export function getClinicalGuidance(
  tumorClass: TumorClass,
  confidence: number,
  gnn: GnnResult | null,
): ClinicalGuidance {
  const pct = (confidence * 100).toFixed(1)
  const consensusText = gnn
    ? gnn.label === tumorClass
      ? `corroborated by similar historical MRI cases (${(gnn.probability * 100).toFixed(1)}% graph match)`
      : `with mixed similarity-graph signals (${gnn.label} at ${(gnn.probability * 100).toFixed(1)}%), warranting close specialist review`
    : 'pending neighborhood graph verification'

  const map: Record<TumorClass, ClinicalGuidance> = {
    Glioma: {
      headline: `Suspected Intra-Axial Glioma (${pct}% confidence)`,
      plainSummary: `Imaging features align with an intra-axial glial tumor pattern, ${consensusText}. Gliomas arise within brain tissue and require multi-sequence MRI and molecular grading.`,
      recommendedActions: [
        'Order multi-planar contrast-enhanced MRI (T1-CE, T2, FLAIR, DWI/ADC) and MR spectroscopy.',
        'Refer to neuro-oncology / neurosurgery for biopsy and WHO CNS5 molecular profiling (IDH1/2, MGMT).',
        'Evaluate peritumoral edema and symptomatic management (e.g., seizure prophylaxis or corticosteroids if clinically indicated).',
      ],
    },
    Meningioma: {
      headline: `Suspected Extra-Axial Meningioma (${pct}% confidence)`,
      plainSummary: `Imaging features suggest a well-circumscribed dural-based mass consistent with meningioma, ${consensusText}. Most meningiomas are slow-growing WHO Grade 1 tumors.`,
      recommendedActions: [
        'Confirm dural attachment ("dural tail") and venous sinus proximity on multi-planar T1-CE MRI.',
        'Consult neurosurgery to weigh active MRI surveillance (for small asymptomatic lesions) vs. microsurgical resection or stereotactic radiosurgery.',
        'Monitor for mass-effect symptoms such as focal weakness, visual changes, or persistent headaches.',
      ],
    },
    Pituitary: {
      headline: `Suspected Sellar / Pituitary Lesion (${pct}% confidence)`,
      plainSummary: `Imaging features localize to the sellar/parasellar region consistent with a pituitary adenoma (PitNET), ${consensusText}.`,
      recommendedActions: [
        'Perform dedicated thin-slice dynamic contrast MRI of the sella turcica to assess optic chiasm compression.',
        'Order a complete anterior pituitary hormone panel (prolactin, IGF-1, morning cortisol, TSH/free T4, LH/FSH).',
        'Schedule formal visual field perimetry testing to check for bitemporal hemianopsia.',
      ],
    },
    Normal: {
      headline: `No Focal Mass Detected (${pct}% confidence)`,
      plainSummary: `No intracranial tumor mass or abnormal midline shift was detected on the screened 2D slice, ${consensusText}.`,
      recommendedActions: [
        'Correlate persistent neurological symptoms (such as headaches or vision changes) with a full 3D volumetric MRI review.',
        'Investigate non-neoplastic causes (vascular, migraine, metabolic, or ophthalmologic) with the referring physician.',
        'Ensure a board-certified radiologist reviews all consecutive slices of the study.',
      ],
    },
  }

  return map[tumorClass]
}

export function generateEvidenceReport(
  tumorClass: TumorClass,
  confidence: number,
  passages: RetrievedPassage[],
  hasReadableDocuments: boolean,
  context?: {
    formData?: PatientFormData
    analysis?: VisionAnalysis | null
    classification?: ClassificationResult | null
    gnn?: GnnResult | null
  },
): string {
  const pct = (confidence * 100).toFixed(1)
  const sources = [...new Set(passages.map((p) => p.documentName))]

  const gnnNote = context?.gnn
    ? context.gnn.label === tumorClass
      ? `Inductive GraphSAGE (k=5 patient-similarity network) independently corroborated ${context.gnn.label} at ${(context.gnn.probability * 100).toFixed(1)}% probability.`
      : `Note: Inductive GraphSAGE predicted ${context.gnn.label} (${(context.gnn.probability * 100).toFixed(1)}%), diverging from the CNN output—flagging this scan for secondary neuroradiology review.`
    : ''

  const spatialNote =
    context?.classification && context?.analysis
      ? `Grad-CAM localization peaked at feature grid (${context.classification.gradcam.peak.x}, ${context.classification.gradcam.peak.y}) on an ${context.classification.gradcam.gridSize}×${context.classification.gradcam.gridSize} map, while heuristic Otsu thresholding estimated ${context.analysis.segmentation.lesionAreaPercent}% relative frame area.`
      : ''

  const symptomNote =
    context?.formData && context.formData.symptoms.length > 0
      ? `Reported clinical presentation (${context.formData.symptoms.join(', ')}) was factored into retrieval ranking.`
      : ''

  const retrievalOrigin = hasReadableDocuments
    ? `TF-IDF dense-lexical retrieval ranked ${passages.length} unique evidence passages across uploaded patient records and the WHO CNS5 reference corpus (${sources.join('; ')}).`
    : `TF-IDF retrieval matched ${passages.length} grounded passages from the embedded WHO CNS5 neuroradiology reference corpus (${sources.join('; ')}).`

  return [
    `Primary Screening Finding: The 4-class CNN identified ${tumorClass} (${pct}% confidence).`,
    gnnNote,
    spatialNote,
    symptomNote,
    retrievalOrigin,
    `Research Disclaimer: Generated by an academic glass-box AI decision-support prototype; requires board-certified radiologist verification and multi-sequence 3D MRI correlation.`,
  ]
    .filter(Boolean)
    .join(' ')
}