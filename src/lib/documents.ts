import type { DocumentKind, UploadedDocument } from '../types'
import { createId, fileToDataUrl } from './imageProcessing'

async function loadPdfjs() {
  const [lib, worker] = await Promise.all([
    import('pdfjs-dist'),
    import('pdfjs-dist/build/pdf.worker.min.mjs?url'),
  ])
  lib.GlobalWorkerOptions.workerSrc = worker.default
  return lib
}

let pdfjsPromise: ReturnType<typeof loadPdfjs> | null = null
function getPdfjs() {
  if (!pdfjsPromise) pdfjsPromise = loadPdfjs()
  return pdfjsPromise
}

async function loadMammoth() {
  const mod = await import('mammoth')
  return mod.default
}

let mammothPromise: ReturnType<typeof loadMammoth> | null = null
function getMammoth() {
  if (!mammothPromise) mammothPromise = loadMammoth()
  return mammothPromise
}

export const MRI_ACCEPT = 'image/png,image/jpeg,image/jpg,image/webp,image/bmp,image/tiff'
export const DOCUMENT_ACCEPT =
  'image/png,image/jpeg,image/jpg,image/webp,application/pdf,text/plain,text/csv,application/vnd.openxmlformats-officedocument.wordprocessingml.document,application/msword'

const MAX_PREVIEW_BYTES = 8 * 1024 * 1024
const MAX_TEXT_CHARS = 4000

export function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`
}

function extensionOf(name: string): string {
  const index = name.lastIndexOf('.')
  return index === -1 ? '' : name.slice(index + 1).toLowerCase()
}

export function classifyDocument(file: File): DocumentKind {
  const type = file.type.toLowerCase()
  const extension = extensionOf(file.name)

  if (type.startsWith('image/')) return 'image'
  if (type === 'application/pdf' || extension === 'pdf') return 'pdf'
  if (
    type === 'text/plain' ||
    type === 'text/csv' ||
    type === 'application/csv' ||
    extension === 'txt' ||
    extension === 'csv' ||
    extension === 'md'
  ) {
    return 'text'
  }
  if (
    type === 'application/vnd.openxmlformats-officedocument.wordprocessingml.document' ||
    extension === 'docx'
  ) {
    return 'docx'
  }
  if (type === 'application/msword' || extension === 'doc') return 'legacy-doc'
  return 'unsupported'
}

function readAsText(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader()
    reader.onload = () => resolve(reader.result as string)
    reader.onerror = () => reject(new Error('Could not read the text file.'))
    reader.readAsText(file)
  })
}

function readAsArrayBuffer(file: File): Promise<ArrayBuffer> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader()
    reader.onload = () => resolve(reader.result as ArrayBuffer)
    reader.onerror = () => reject(new Error('Could not read the file.'))
    reader.readAsArrayBuffer(file)
  })
}

function truncate(text: string): string {
  const collapsed = text.replace(/\s+\n/g, '\n').trim()
  if (collapsed.length <= MAX_TEXT_CHARS) return collapsed
  return `${collapsed.slice(0, MAX_TEXT_CHARS)}\n\n… truncated at ${MAX_TEXT_CHARS} characters`
}

async function processPdf(file: File): Promise<Partial<UploadedDocument>> {
  const pdfjsLib = await getPdfjs()
  const data = new Uint8Array(await readAsArrayBuffer(file))
  const loadingTask = pdfjsLib.getDocument({ data })
  const pdf = await loadingTask.promise

  const page = await pdf.getPage(1)
  const baseViewport = page.getViewport({ scale: 1 })
  const scale = Math.min(2, 900 / baseViewport.width)
  const viewport = page.getViewport({ scale })

  const canvas = document.createElement('canvas')
  canvas.width = Math.max(1, Math.floor(viewport.width))
  canvas.height = Math.max(1, Math.floor(viewport.height))

  const textContent = await page.getTextContent()
  const text = textContent.items
    .map((item) => ('str' in item ? item.str : ''))
    .join(' ')
    .trim()

  await page.render({ canvas, viewport }).promise

  return {
    previewUrl: canvas.toDataURL('image/png'),
    pageCount: pdf.numPages,
    extractedText: text ? truncate(text) : undefined,
  }
}

async function processDocx(file: File): Promise<Partial<UploadedDocument>> {
  const mammoth = await getMammoth()
  const arrayBuffer = await readAsArrayBuffer(file)
  const result = await mammoth.extractRawText({ arrayBuffer })
  const text = result.value.trim()
  const failures = result.messages.filter((m) => m.type === 'error')

  return {
    extractedText: text ? truncate(text) : undefined,
    error: failures.length > 0 ? failures[0].message : undefined,
  }
}

async function processLegacyDoc(): Promise<Partial<UploadedDocument>> {
  return {
    error:
      'Legacy .doc (Word 97-2003) is a binary format and cannot be parsed in the browser. The file was attached to the case, but no text could be extracted. Re-save as .docx or PDF to enable extraction.',
  }
}

export async function processDocument(file: File): Promise<UploadedDocument> {
  const kind = classifyDocument(file)
  const base: UploadedDocument = {
    id: createId('doc'),
    name: file.name,
    size: file.size,
    mimeType: file.type || 'application/octet-stream',
    kind,
    status: 'ready',
  }

  if (kind === 'unsupported') {
    return { ...base, status: 'error', error: 'Unsupported file type.' }
  }

  try {
    if (kind === 'image') {
      if (file.size > MAX_PREVIEW_BYTES) {
        return {
          ...base,
          status: 'error',
          error: `Image is larger than ${formatBytes(MAX_PREVIEW_BYTES)} and was not loaded.`,
        }
      }
      return { ...base, previewUrl: await fileToDataUrl(file) }
    }

    if (kind === 'text') {
      return { ...base, extractedText: truncate(await readAsText(file)) }
    }

    if (kind === 'pdf') {
      return { ...base, ...(await processPdf(file)) }
    }

    if (kind === 'docx') {
      return { ...base, ...(await processDocx(file)) }
    }

    return { ...base, ...(await processLegacyDoc()) }
  } catch (error) {
    const message = error instanceof Error ? error.message : 'Unknown error while parsing the file.'
    return { ...base, status: 'error', error: message }
  }
}
