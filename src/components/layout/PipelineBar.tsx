import { Check, FlaskConical } from 'lucide-react'
import { PIPELINE_STEPS } from '../../data/mockData'

export default function PipelineBar() {
  return (
    <div className="flex flex-wrap items-center gap-2 px-6 py-3">
      {PIPELINE_STEPS.map((step, i) => (
        <div key={step.label} className="flex items-center gap-2">
          <span
            className={
              step.status === 'live'
                ? 'flex items-center gap-1.5 rounded-full border border-teal-500/40 bg-teal-500/5 px-2.5 py-1 text-[10px] font-medium text-teal-400'
                : 'flex items-center gap-1.5 rounded-full border border-slate-700 bg-slate-800/40 px-2.5 py-1 text-[10px] font-medium text-slate-500'
            }
            title={
              step.status === 'live'
                ? 'Active pipeline stage — computed and evaluated for scan'
                : 'Active multi-modal inference step'
            }
          >
            {step.status === 'live' ? (
              <Check className="h-3 w-3" />
            ) : (
              <FlaskConical className="h-3 w-3" />
            )}
            {step.label}
          </span>
          {i < PIPELINE_STEPS.length - 1 && (
            <span className="text-slate-600">›</span>
          )}
        </div>
      ))}
    </div>
  )
}
