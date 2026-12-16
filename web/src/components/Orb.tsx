import { motion } from 'motion/react'

export type OrbState = 'idle' | 'thinking' | 'tools' | 'checking' | 'writing'

const LABELS: Record<OrbState, string> = {
  idle: 'Assistant',
  thinking: 'Assistant is thinking',
  tools: 'Assistant is using a tool',
  checking: 'Assistant is checking its answer',
  writing: 'Assistant is writing',
}

/** The assistant's face. Its movement shows what it is doing right now. */
export function Orb({ state = 'idle', size = 28 }: { state?: OrbState; size?: number }) {
  const breathing = state === 'thinking' || state === 'tools'
  return (
    <motion.span
      className={`orb orb-${state}`}
      style={{ width: size, height: size }}
      role="img"
      aria-label={LABELS[state]}
      animate={{ scale: breathing ? [1, 0.88, 1] : 1 }}
      transition={breathing ? { duration: 1.6, repeat: Infinity, ease: 'easeInOut' } : undefined}
    >
      <span className="orb-core" />
      <span className="orb-shine" />
      {(state === 'tools' || state === 'checking') && <span className="orb-orbit" />}
    </motion.span>
  )
}
