import type { GnnResult, PatientFormData, TumorClass } from '../types'

export interface ModalityContribution {
    modality: 'MRI Vision + GraphSAGE' | 'Clinical Symptoms & Labs' | 'Patient Medical Records'
    active: boolean
    summary: string
    classDeltas: Record<TumorClass, number>
}

export interface MultimodalPrediction {
    label: TumorClass
    probability: number
    unimodalLabel: TumorClass
    unimodalProbability: number
    probabilities: {
        label: TumorClass
        unimodalProb: number
        multimodalProb: number
        delta: number
    }[]
    contributions: ModalityContribution[]
    activeModalityCount: number
}

const CLASSES: TumorClass[] = ['Glioma', 'Meningioma', 'Pituitary', 'Normal']

const SYMPTOM_WEIGHTS: Record<string, Partial<Record<TumorClass, number>>> = {
    Headache: { Glioma: 0.14, Meningioma: 0.14, Pituitary: 0.1, Normal: -0.22 },
    Seizures: { Glioma: 0.32, Meningioma: 0.22, Pituitary: -0.05, Normal: -0.35 },
    'Nausea / Vomiting': { Glioma: 0.16, Meningioma: 0.12, Pituitary: 0.08, Normal: -0.2 },
    'Vision Change': { Pituitary: 0.34, Meningioma: 0.12, Glioma: 0.08, Normal: -0.3 },
    Weakness: { Glioma: 0.26, Meningioma: 0.2, Pituitary: -0.05, Normal: -0.28 },
    'Speech Difficulty': { Glioma: 0.28, Meningioma: 0.18, Pituitary: -0.05, Normal: -0.28 },
    'Memory / Confusion': { Glioma: 0.22, Meningioma: 0.16, Pituitary: 0.04, Normal: -0.24 },
    'Balance Issues': { Glioma: 0.18, Meningioma: 0.18, Pituitary: 0.05, Normal: -0.22 },
}

const DOCUMENT_LEXICON: Record<TumorClass, string[]> = {
    Glioma: [
        'glioma',
        'glioblastoma',
        'astrocytoma',
        'oligodendroglioma',
        'intra-axial',
        'intraaxial',
        'ring enhancement',
        'idh1',
        'idh2',
        'mgmt',
        'necrosis',
    ],
    Meningioma: [
        'meningioma',
        'extra-axial',
        'extraaxial',
        'dural tail',
        'dural attachment',
        'arachnoid',
        'csf cleft',
        'nf2',
    ],
    Pituitary: [
        'pituitary',
        'adenoma',
        'pitnet',
        'sella',
        'sellar',
        'suprasellar',
        'optic chiasm',
        'bitemporal',
        'prolactinoma',
    ],
    Normal: [
        'unremarkable',
        'normal parenchyma',
        'no focal mass',
        'no intracranial mass',
        'normal brain mri',
        'negative study',
    ],
}

function softmax(logits: number[]): number[] {
    const max = Math.max(...logits)
    const exps = logits.map((l) => Math.exp(l - max))
    const sum = exps.reduce((a, b) => a + b, 0)
    return exps.map((e) => e / sum)
}

function zeroVector(): Record<TumorClass, number> {
    return { Glioma: 0, Meningioma: 0, Pituitary: 0, Normal: 0 }
}

/**
 * Fuses image-based GraphSAGE log-odds with tabular clinical symptoms/labs
 * and extracted patient medical record signals into a calibrated posterior.
 */
export function computeMultimodalPrediction(
    gnn: GnnResult,
    formData: PatientFormData,
): MultimodalPrediction {
    // 1. Base log-odds from GraphSAGE (which already aggregates CNN + Grad-CAM + k-NN)
    const baseProbs = CLASSES.map((cls) => {
        const found = gnn.probabilities.find((p) => p.label === cls)
        return Math.max(found ? found.probability : 1e-4, 1e-4)
    })
    const baseLogits = baseProbs.map((p) => Math.log(p))

    // 2. Clinical Symptoms, Demographics & Labs Stream
    const clinicalDeltas = zeroVector()
    const clinicalNotes: string[] = []

    if (formData.symptoms.length > 0) {
        for (const sym of formData.symptoms) {
            const weights = SYMPTOM_WEIGHTS[sym]
            if (!weights) continue
            for (const cls of CLASSES) {
                clinicalDeltas[cls] += weights[cls] ?? 0
            }
        }
        clinicalNotes.push(`Symptoms (${formData.symptoms.join(', ')})`)
    } else {
        clinicalDeltas.Normal += 0.18
        clinicalNotes.push('No acute neurological symptoms reported')
    }

    // Age & Lab calibration
    if (formData.age >= 50) {
        clinicalDeltas.Glioma += 0.08
        clinicalDeltas.Meningioma += 0.08
    }
    const prolactinVal = parseFloat(formData.labs.prolactin)
    if (!Number.isNaN(prolactinVal) && prolactinVal > 25) {
        clinicalDeltas.Pituitary += 0.45
        clinicalNotes.push(`Elevated Prolactin (${prolactinVal} ng/mL)`)
    }

    // Clamp clinical logit shift so imaging remains primary anchor while clinical data meaningfully calibrates borderline cases
    for (const cls of CLASSES) {
        clinicalDeltas[cls] = Math.max(-0.65, Math.min(0.65, clinicalDeltas[cls]))
    }

    // 3. Extracted Patient Medical Records Stream
    const docDeltas = zeroVector()
    const allDocs = [...formData.medicalHistory, ...formData.clinicalReports]
    const readableDocs = allDocs.filter(
        (d) => d.status === 'ready' && Boolean(d.extractedText?.trim()),
    )
    const matchedKeywords: string[] = []

    if (readableDocs.length > 0) {
        const combinedText = readableDocs
            .map((d) => d.extractedText ?? '')
            .join(' ')
            .toLowerCase()

        for (const cls of CLASSES) {
            let hits = 0
            for (const term of DOCUMENT_LEXICON[cls]) {
                if (combinedText.includes(term)) {
                    hits += 1
                    if (matchedKeywords.length < 4) matchedKeywords.push(term)
                }
            }
            docDeltas[cls] = Math.min(0.55, hits * 0.16)
        }
    }

    // 4. Fuse all 3 streams in log-odds space
    const fusedLogits = CLASSES.map(
        (cls, i) => baseLogits[i] + clinicalDeltas[cls] + docDeltas[cls],
    )
    const fusedProbs = softmax(fusedLogits)

    const unimodalBestIdx = baseProbs.indexOf(Math.max(...baseProbs))
    const fusedBestIdx = fusedProbs.indexOf(Math.max(...fusedProbs))

    const probabilities = CLASSES.map((cls, i) => ({
        label: cls,
        unimodalProb: baseProbs[i],
        multimodalProb: fusedProbs[i],
        delta: fusedProbs[i] - baseProbs[i],
    }))

    const hasClinicalInput = formData.symptoms.length > 0 || (!Number.isNaN(prolactinVal) && prolactinVal > 25)
    const hasDocInput = readableDocs.length > 0

    const contributions: ModalityContribution[] = [
        {
            modality: 'MRI Vision + GraphSAGE',
            active: true,
            summary: `Primary imaging anchor (${gnn.label} at ${(gnn.probability * 100).toFixed(1)}% across k=${gnn.neighbours.length} neighbors)`,
            classDeltas: zeroVector(),
        },
        {
            modality: 'Clinical Symptoms & Labs',
            active: hasClinicalInput,
            summary: clinicalNotes.join(' · '),
            classDeltas: clinicalDeltas,
        },
        {
            modality: 'Patient Medical Records',
            active: hasDocInput,
            summary: hasDocInput
                ? `${readableDocs.length} record(s) parsed${matchedKeywords.length > 0 ? ` (matched: ${matchedKeywords.join(', ')})` : ''}`
                : 'No external records uploaded (neutral prior)',
            classDeltas: docDeltas,
        },
    ]

    return {
        label: CLASSES[fusedBestIdx],
        probability: fusedProbs[fusedBestIdx],
        unimodalLabel: CLASSES[unimodalBestIdx],
        unimodalProbability: baseProbs[unimodalBestIdx],
        probabilities,
        contributions,
        activeModalityCount: 1 + (hasClinicalInput ? 1 : 0) + (hasDocInput ? 1 : 0),
    }
}