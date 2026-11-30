import { Check } from 'lucide-react'
import type { WorkflowStep } from '../../types'
import { WORKFLOW_STEPS } from '../../data/mockData'

interface StepTabsProps {
  activeStep: WorkflowStep
  onStepChange: (step: WorkflowStep) => void
  maxUnlockedStep: WorkflowStep
}

export default function StepTabs({ activeStep, onStepChange, maxUnlockedStep }: StepTabsProps) {
  return (
    <div className="grid w-full grid-cols-1 gap-3.5 px-7 py-4 md:grid-cols-2 xl:grid-cols-4">
      {WORKFLOW_STEPS.map(({ step, title, subtitle }) => {
        const isActive = activeStep === step
        const isCompleted = step < activeStep && step <= maxUnlockedStep
        const isUnlocked = step <= maxUnlockedStep

        return (
          <button
            key={step}
            type="button"
            disabled={!isUnlocked}
            onClick={() => isUnlocked && onStepChange(step as WorkflowStep)}
            className={`flex items-start gap-3.5 rounded-xl border p-4 text-left transition ${isActive
                ? 'border-teal-700 bg-white shadow-sm ring-1 ring-teal-700/20'
                : isUnlocked
                  ? 'border-slate-300 bg-[#f8fafc] hover:border-slate-400 hover:bg-white'
                  : 'cursor-not-allowed border-slate-200/80 bg-slate-100/70 opacity-60'
              }`}
          >
            <span
              className={`flex h-9 w-9 shrink-0 items-center justify-center rounded-full text-sm font-bold ${isActive
                  ? 'bg-teal-700 text-white'
                  : isCompleted
                    ? 'bg-emerald-600 text-white'
                    : 'border border-slate-300 bg-slate-200/80 text-slate-700'
                }`}
            >
              {isCompleted ? <Check className="h-4 w-4" /> : step}
            </span>
            <div className="min-w-0">
              <div
                className={`text-sm font-bold ${isActive ? 'text-slate-950' : 'text-slate-800'
                  }`}
              >
                {title}
              </div>
              <div className="mt-0.5 text-xs text-slate-500">{subtitle}</div>
            </div>
          </button>
        )
      })}
    </div>
  )
}