import { ChevronDown, FileText, RotateCw, ShieldAlert, ShieldCheck } from 'lucide-react'
import { motion } from 'motion/react'
import { useState } from 'react'
import type { Grounding, Message } from '../api'
import type { Live } from '../useChat'
import { CopyButton, Markdown } from './Markdown'
import { Orb, type OrbState } from './Orb'
import { Collapse, Steps } from './Steps'

function Summary({ text }: { text: string }) {
  const [open, setOpen] = useState(false)
  return (
    <div className="summary">
      <button type="button" onClick={() => setOpen(!open)} aria-expanded={open}>
        Older messages summarized
        <ChevronDown size={14} className="chevron" aria-hidden />
      </button>
      <Collapse open={open}>
        <div className="summary-text">
          <p>
            This chat got long, so the assistant now reads this summary instead of the messages above. They are all
            still saved.
          </p>
          <Markdown text={text} />
        </div>
      </Collapse>
    </div>
  )
}

/** Whether an answer from the user's documents stuck to them. */
function Check({ grounding }: { grounding: Grounding }) {
  if (grounding.verdict === 'supported') {
    return (
      <p className="check ok">
        <ShieldCheck size={16} aria-hidden /> Checked against your documents
      </p>
    )
  }
  return (
    <div className="check warn">
      <p>
        <ShieldAlert size={16} aria-hidden />
        {grounding.verdict === 'partly' ? 'Some of this' : 'This'} isn’t backed by your documents
      </p>
      {grounding.issues.length > 0 && (
        <ul>
          {grounding.issues.map((issue, i) => (
            <li key={i}>{issue}</li>
          ))}
        </ul>
      )}
    </div>
  )
}

const appear = { initial: { opacity: 0, y: 8 }, animate: { opacity: 1, y: 0 } }

export function UserMessage({ message, isNew }: { message: Extract<Message, { role: 'user' }>; isNew?: boolean }) {
  return (
    <>
      {message.summary && <Summary text={message.summary} />}
      <motion.article className="message user" aria-label="You" {...(isNew ? appear : {})}>
        {message.attachments.length > 0 && (
          <div className="chips">
            {message.attachments.map((name) => (
              <span className="chip" key={name}>
                <FileText size={14} aria-hidden />
                {name}
              </span>
            ))}
          </div>
        )}
        <div className="bubble">{message.content}</div>
      </motion.article>
    </>
  )
}

export function AssistantMessage({ message }: { message: Extract<Message, { role: 'assistant' }> }) {
  return (
    <article className="message assistant" aria-label="Assistant">
      <Orb />
      <div className="answer">
        <Steps steps={message.steps} running={false} />
        {message.content && (
          <>
            <div className="prose">
              <Markdown text={message.content} />
            </div>
            {message.grounding && <Check grounding={message.grounding} />}
            <div className="actions">
              <CopyButton label="Copy answer" text={() => message.content} />
            </div>
          </>
        )}
      </div>
    </article>
  )
}

export function LiveReply({ live }: { live: Live }) {
  const usingTool = live.steps.some((s) => s.result === null)
  const state: OrbState = live.checking ? 'checking' : usingTool ? 'tools' : live.text ? 'writing' : 'thinking'
  return (
    <article className="message assistant" aria-label="Assistant" aria-busy="true">
      <Orb state={state} />
      <div className="answer">
        <Steps steps={live.steps} running />
        {live.text ? (
          <div className="prose streaming">
            <Markdown text={live.text} />
          </div>
        ) : (
          !usingTool && <p className="status shimmer">Thinking</p>
        )}
        {live.checking && <p className="status shimmer">Checking the answer against your documents</p>}
      </div>
    </article>
  )
}

export function Unanswered({ error, onRetry }: { error: string | null; onRetry: () => void }) {
  return (
    <motion.div className={error ? 'notice error' : 'notice'} role={error ? 'alert' : undefined} {...appear}>
      <div>
        <strong>{error ? 'The assistant couldn’t answer' : 'This response was interrupted'}</strong>
        {error && <p>{error}</p>}
      </div>
      <button type="button" className="button" onClick={onRetry}>
        <RotateCw size={15} aria-hidden /> Try again
      </button>
    </motion.div>
  )
}
