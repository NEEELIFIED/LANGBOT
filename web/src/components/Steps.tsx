import { ChevronDown, TriangleAlert } from 'lucide-react'
import { AnimatePresence, motion } from 'motion/react'
import { useState, type ReactNode } from 'react'
import type { Step } from '../api'
import { describeTool, stepLabel } from '../tools'
import { Markdown } from './Markdown'

export function Collapse({ open, children }: { open: boolean; children: ReactNode }) {
  return (
    <AnimatePresence initial={false}>
      {open && (
        <motion.div
          initial={{ height: 0, opacity: 0 }}
          animate={{ height: 'auto', opacity: 1 }}
          exit={{ height: 0, opacity: 0 }}
          style={{ overflow: 'hidden' }}
        >
          {children}
        </motion.div>
      )}
    </AnimatePresence>
  )
}

function StepRow({ step, running }: { step: Step; running: boolean }) {
  const [open, setOpen] = useState(false)
  const failed = step.error || (step.result === null && !running)
  const pending = step.result === null && running
  const Icon = failed ? TriangleAlert : describeTool(step.name).icon
  return (
    <li className={failed ? 'step failed' : 'step'}>
      <button type="button" onClick={() => setOpen(!open)} aria-expanded={open}>
        <Icon size={15} aria-hidden />
        <span className={pending ? 'shimmer' : undefined}>{stepLabel(step.name, step.args, !pending)}</span>
        <ChevronDown size={14} className="chevron" aria-hidden />
      </button>
      <Collapse open={open}>
        <div className="step-detail">
          {step.result === null ? (
            <p>{running ? 'Waiting for the result.' : 'No result: the response was stopped.'}</p>
          ) : (
            <Markdown text={step.result} />
          )}
        </div>
      </Collapse>
    </li>
  )
}

/** A reply's tool calls: listed while they run, then folded into "Used N tools". */
export function Steps({ steps, running }: { steps: Step[]; running: boolean }) {
  const [chosen, setChosen] = useState<boolean | null>(null)
  if (!steps.length) return null
  const open = chosen ?? running
  return (
    <div className="steps">
      <button type="button" className="steps-toggle" onClick={() => setChosen(!open)} aria-expanded={open}>
        {running ? 'Using tools' : `Used ${steps.length} tool${steps.length === 1 ? '' : 's'}`}
        <ChevronDown size={14} className="chevron" aria-hidden />
      </button>
      <Collapse open={open}>
        <ul>
          {steps.map((step) => (
            <StepRow key={step.id} step={step} running={running} />
          ))}
        </ul>
      </Collapse>
    </div>
  )
}
