import type { CohortPatient, TumorClass } from '../types'

export interface PipelineStep {
  label: string
  status: 'live' | 'demo'
}

export const PIPELINE_STEPS: PipelineStep[] = [
  { label: 'MRI Upload', status: 'live' },
  { label: 'Preprocessing', status: 'live' },
  { label: 'CNN Feature Extraction', status: 'live' },
  { label: 'Lesion Masking', status: 'live' },
  { label: 'Grad-CAM Explainability', status: 'live' },
  { label: 'GNN Graph Construction', status: 'live' },
  { label: 'GNN Prediction', status: 'live' },
  { label: 'Evidence Retrieval', status: 'live' },
  { label: 'Report Generation', status: 'live' },
]

export const WORKFLOW_STEPS = [
  { step: 1, title: 'Patient Intake & MRI Upload', subtitle: 'Form & Scan Acquisition' },
  { step: 2, title: 'Segmentation & CNN Vision', subtitle: 'Lesion Mask & Classification' },
  { step: 3, title: 'GNN Patient Network', subtitle: 'Similar-case GraphSAGE' },
  { step: 4, title: 'AI-Assisted Research Report', subtitle: 'Multimodal CNN + GNN Findings' },
] as const

export const SYMPTOMS = [
  'Headache',
  'Seizures',
  'Nausea / Vomiting',
  'Vision Change',
  'Weakness',
  'Speech Difficulty',
  'Memory / Confusion',
  'Balance Issues',
] as const

export const MRI_SEQUENCES = ['T1', 'T1CE', 'T2', 'FLAIR'] as const

export const CLASS_COLORS: Record<TumorClass, string> = {
  Glioma: '#ef4444',
  Meningioma: '#f59e0b',
  Pituitary: '#3b82f6',
  Normal: '#22c55e',
}

export const CLASS_TAG_COLORS: Record<TumorClass, string> = {
  Glioma: 'bg-red-500/20 text-red-400 border-red-500/30',
  Meningioma: 'bg-amber-500/20 text-amber-400 border-amber-500/30',
  Pituitary: 'bg-blue-500/20 text-blue-400 border-blue-500/30',
  Normal: 'bg-green-500/20 text-green-400 border-green-500/30',
}

const diagnoses: TumorClass[] = ['Glioma', 'Meningioma', 'Pituitary', 'Normal', 'Glioma', 'Meningioma']

export const COHORT_PATIENTS: CohortPatient[] = Array.from({ length: 100 }, (_, i) => ({
  id: `Demo record #${String(i).padStart(3, '0')}`,
  age: 30 + (i * 7) % 50,
  gender: i % 3 === 0 ? 'Female' : 'Male',
  diagnosis: diagnoses[i % diagnoses.length],
}))

export const CLINICAL_EVIDENCE: Record<TumorClass, { overview: string; management: string }> = {
  Glioma: {
    overview:
      'Gliomas are diffuse infiltrating astrocytic tumours and the most common primary intracranial malignancy in adults. They are graded histologically (WHO grade II to IV); grade IV glioblastoma is highly cellular with microvascular proliferation and necrosis. Presentation is typically progressive, with headache, seizures and focal neurological deficit depending on location. Imaging shows an infiltrative, poorly demarcated lesion that enhances irregularly and crosses the corpus callosum in high-grade disease.',
    management:
      'Management is multidisciplinary. Maximum safe surgical resection gives the greatest survival benefit and is standard where feasible. Adjuvant radiotherapy with concurrent temozolomide is the backbone for high-grade glioma, followed by adjuvant temozolomide; tumour-treating fields add benefit in newly diagnosed glioblastoma. Prognosis correlates strongly with age, performance status, extent of resection and molecular markers (IDH mutation, MGMT promoter methylation).',
  },
  Meningioma: {
    overview:
      'Meningiomas are tumors arising from arachnoidal cap cells of the meninges and are the most common primary intracranial tumor. The majority are WHO grade I and slow-growing, with a peak incidence in middle-aged and elderly adults and a female predominance. They may be asymptomatic and discovered incidentally. Symptomatic presentation depends on location and can include headache, seizures, focal deficits or visual compromise when located along the skull base.',
    management:
      'Management is determined by size, location, growth and symptoms. Small asymptomatic lesions can be followed with serial imaging. Complete surgical resection (Simpson grade I) is curative for most grade I meningiomas. Atypical (grade II) and anaplastic (grade III) meningiomas have higher recurrence and may require adjuvant radiotherapy after subtotal resection. Stereotactic radiosurgery is an option for residual or recurrent disease and for surgically inaccessible skull-base lesions, especially in elderly patients.',
  },
  Pituitary: {
    overview:
      'Pituitary adenomas are benign neuroendocrine tumours arising from cells of the anterior pituitary. They are common incidental findings and are divided by size into microadenomas (under 10 mm) and macroadenomas. Clinical effects arise from mass effect (bitemporal hemianopia, headache, raised intracranial pressure) or hormone excess, most commonly prolactinoma, followed by growth hormone and ACTH-secreting tumours. Macroadenomas can compress the normal gland and cause hypopituitarism.',
    management:
      'Prolactinomas are treated first-line with a dopamine agonist (cabergoline), with normalisation of prolactin and frequent tumour shrinkage. Non-functioning adenomas and hormone-secreting tumours unresponsive to medical therapy are managed with transsphenoidal surgery, which is the approach of choice for most lesions given the absence of normal gland between the tumour and the cavernous sinus. Radiotherapy is reserved for residual, recurrent or incompletely resected disease.',
  },
  Normal: {
    overview:
      'Normal studies show symmetrical cerebral hemispheres with preserved grey-white differentiation, no focal mass, no abnormal enhancement, no midline shift and no hydrocephalus. Ventricles and sulci are normal in size and configuration for age, and the cerebellum, brainstem and intracranial vessels appear unremarkable. No features of neoplasm, infarct, haemorrhage or significant demyelinating disease are identified on the sequences provided.',
    management:
      'No intracranial abnormality is identified, so no lesion-specific treatment is indicated. Clinical correlation is recommended: if the study was requested because of headache, seizures or focal deficit, those symptoms may have an extracranial or non-structural explanation and should be evaluated further. Routine follow-up imaging is not indicated unless new or progressive symptoms develop, in which case repeat imaging or additional sequences may be appropriate.',
  },
}

