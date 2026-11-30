import { useRef, useState } from 'react'
import type { LucideIcon } from 'lucide-react'
import { Upload } from 'lucide-react'

interface FileDropzoneProps {
  label: string
  hint: string
  accept: string
  icon: LucideIcon
  multiple?: boolean
  onFiles: (files: File[]) => void
}

export default function FileDropzone({
  label,
  hint,
  accept,
  icon: Icon,
  multiple = false,
  onFiles,
}: FileDropzoneProps) {
  const inputRef = useRef<HTMLInputElement>(null)
  const [dragOver, setDragOver] = useState(false)

  const emit = (list: FileList | null) => {
    if (!list || list.length === 0) return
    onFiles(Array.from(list))
  }

  return (
    <div
      className={`cursor-pointer rounded-xl border-2 border-dashed px-4 py-6 text-center transition ${
        dragOver
          ? 'border-cyan-500/60 bg-cyan-500/10'
          : 'border-slate-600/50 bg-navy-900/40 hover:border-slate-500'
      }`}
      onDragOver={(e) => {
        e.preventDefault()
        setDragOver(true)
      }}
      onDragLeave={() => setDragOver(false)}
      onDrop={(e) => {
        e.preventDefault()
        setDragOver(false)
        emit(e.dataTransfer.files)
      }}
      onClick={() => inputRef.current?.click()}
      onKeyDown={(e) => {
        if (e.key === 'Enter' || e.key === ' ') {
          e.preventDefault()
          inputRef.current?.click()
        }
      }}
      role="button"
      tabIndex={0}
    >
      <input
        ref={inputRef}
        type="file"
        accept={accept}
        multiple={multiple}
        className="hidden"
        onChange={(e) => {
          emit(e.target.files)
          e.target.value = ''
        }}
      />
      <div className="mb-2 flex items-center justify-center gap-2">
        <Icon className="h-4 w-4 text-cyan-400" />
        <span className="text-sm font-medium text-slate-200">{label}</span>
        <Upload className="h-3.5 w-3.5 text-slate-500" />
      </div>
      <p className="text-[11px] leading-relaxed text-slate-500">{hint}</p>
    </div>
  )
}
