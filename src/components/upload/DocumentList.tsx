import { useState } from 'react'
import {
  AlertTriangle,
  ChevronDown,
  ChevronRight,
  FileText,
  FileType2,
  ImageIcon,
  Table,
  X,
} from 'lucide-react'
import type { DocumentKind, UploadedDocument } from '../../types'
import { formatBytes } from '../../lib/documents'

const KIND_META: Record<DocumentKind, { label: string; icon: typeof FileText; className: string }> = {
  image: { label: 'Image', icon: ImageIcon, className: 'bg-cyan-500/10 text-cyan-300 border-cyan-500/30' },
  pdf: { label: 'PDF', icon: FileText, className: 'bg-red-500/10 text-red-300 border-red-500/30' },
  text: { label: 'Text', icon: Table, className: 'bg-green-500/10 text-green-300 border-green-500/30' },
  docx: { label: 'DOCX', icon: FileType2, className: 'bg-blue-500/10 text-blue-300 border-blue-500/30' },
  'legacy-doc': { label: 'DOC', icon: FileType2, className: 'bg-amber-500/10 text-amber-300 border-amber-500/30' },
  unsupported: { label: '?', icon: FileText, className: 'bg-slate-500/10 text-slate-300 border-slate-500/30' },
}

interface DocumentListProps {
  documents: UploadedDocument[]
  onRemove: (id: string) => void
  emptyLabel: string
}

function DocumentRow({ doc, onRemove }: { doc: UploadedDocument; onRemove: (id: string) => void }) {
  const [open, setOpen] = useState(false)
  const meta = KIND_META[doc.kind]
  const Icon = meta.icon
  const hasDetails = Boolean(doc.extractedText || doc.error)

  return (
    <div className="rounded-lg border border-slate-700/50 bg-navy-900/40">
      <div className="flex items-center gap-3 p-3">
        {doc.previewUrl ? (
          <img
            src={doc.previewUrl}
            alt={doc.name}
            className="h-11 w-11 shrink-0 rounded-md border border-slate-700/60 bg-black/40 object-cover"
          />
        ) : (
          <div className="flex h-11 w-11 shrink-0 items-center justify-center rounded-md border border-slate-700/60 bg-navy-950/60">
            <Icon className="h-4 w-4 text-slate-400" />
          </div>
        )}

        <div className="min-w-0 flex-1">
          <div className="flex items-center gap-2">
            <span className="truncate text-xs font-medium text-white">{doc.name}</span>
            <span className={`shrink-0 rounded border px-1.5 py-0.5 text-[9px] font-medium ${meta.className}`}>
              {meta.label}
            </span>
          </div>
          <div className="mt-0.5 flex items-center gap-2 text-[10px] text-slate-500">
            <span>{formatBytes(doc.size)}</span>
            {doc.pageCount !== undefined && <span>{doc.pageCount} page(s)</span>}
            {doc.status === 'error' && (
              <span className="flex items-center gap-1 text-red-400">
                <AlertTriangle className="h-3 w-3" /> failed
              </span>
            )}
            {doc.error && doc.status !== 'error' && (
              <span className="flex items-center gap-1 text-amber-400">
                <AlertTriangle className="h-3 w-3" /> partial
              </span>
            )}
          </div>
        </div>

        {hasDetails && (
          <button
            type="button"
            onClick={() => setOpen((v) => !v)}
            className="rounded-md p-1 text-slate-500 transition hover:text-cyan-400"
            aria-label={open ? 'Hide preview' : 'Show preview'}
          >
            {open ? <ChevronDown className="h-4 w-4" /> : <ChevronRight className="h-4 w-4" />}
          </button>
        )}

        <button
          type="button"
          onClick={() => onRemove(doc.id)}
          className="rounded-md p-1 text-slate-600 transition hover:text-red-400"
          aria-label={`Remove ${doc.name}`}
        >
          <X className="h-4 w-4" />
        </button>
      </div>

      {open && hasDetails && (
        <div className="border-t border-slate-700/40 px-3 py-2">
          {doc.error && (
            <p className="mb-2 rounded border border-amber-500/30 bg-amber-500/5 px-2 py-1.5 text-[10px] leading-relaxed text-amber-300">
              {doc.error}
            </p>
          )}
          {doc.extractedText ? (
            <pre className="max-h-40 overflow-auto whitespace-pre-wrap break-words text-[10px] leading-relaxed text-slate-400">
              {doc.extractedText}
            </pre>
          ) : (
            !doc.error && <p className="text-[10px] text-slate-500">No text could be extracted.</p>
          )}
        </div>
      )}
    </div>
  )
}

export default function DocumentList({ documents, onRemove, emptyLabel }: DocumentListProps) {
  if (documents.length === 0) {
    return <p className="rounded-lg border border-slate-800/60 bg-navy-900/20 px-3 py-3 text-[11px] text-slate-600">{emptyLabel}</p>
  }

  return (
    <div className="space-y-2">
      {documents.map((doc) => (
        <DocumentRow key={doc.id} doc={doc} onRemove={onRemove} />
      ))}
    </div>
  )
}
