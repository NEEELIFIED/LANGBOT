import { Trash2 } from 'lucide-react'
import { AnimatePresence, motion } from 'motion/react'
import { useEffect, useState } from 'react'
import { api, type Memories, type MemoryKind } from '../api'

const KINDS: Record<MemoryKind, { tab: string; about: string; empty: string }> = {
  semantic: {
    tab: 'About you',
    about: 'Facts you have mentioned about yourself.',
    empty: 'Nothing yet. Tell me about yourself in any chat, such as your job or a project.',
  },
  procedural: {
    tab: 'Preferences',
    about: 'How you want the assistant to behave.',
    empty: 'Nothing yet. Tell me how you like your answers, such as “keep them short”.',
  },
  episodic: {
    tab: 'Past chats',
    about:
      'A short summary of each chat, written when you move on. Deleting one also makes that chat impossible to search.',
    empty: 'Nothing yet. A chat is summarized after you start or open another one.',
  },
}

export function MemoryPanel({ onError }: { onError: (message: string) => void }) {
  const [memories, setMemories] = useState<Memories | null>(null)
  const [kind, setKind] = useState<MemoryKind>('semantic')

  useEffect(() => {
    api.memories().then(setMemories).catch((e: Error) => onError(e.message))
  }, [onError])

  async function forget(id: string) {
    try {
      await api.deleteMemory(id)
      setMemories((all) => all && { ...all, [kind]: all[kind].filter((m) => m.id !== id) })
    } catch (error) {
      onError((error as Error).message)
    }
  }

  return (
    <>
      <p className="muted">What the assistant remembers in every chat. Delete anything you don’t want it to use.</p>
      <div className="tabs" role="tablist" aria-label="Kind of memory">
        {(Object.keys(KINDS) as MemoryKind[]).map((key) => (
          <button key={key} type="button" role="tab" aria-selected={key === kind} onClick={() => setKind(key)}>
            {key === kind && <motion.span layoutId="active-tab" className="tab-mark" />}
            <span>
              {KINDS[key].tab}
              {memories && memories[key].length > 0 && <span className="badge">{memories[key].length}</span>}
            </span>
          </button>
        ))}
      </div>
      <p className="muted">{KINDS[kind].about}</p>
      {!memories ? (
        <p className="muted shimmer">Loading</p>
      ) : memories[kind].length === 0 ? (
        <p className="empty">{KINDS[kind].empty}</p>
      ) : (
        <ul className="rows" key={kind}>
          <AnimatePresence initial={false}>
            {memories[kind].map((memory) => (
              <motion.li key={memory.id} layout exit={{ opacity: 0, x: 40 }}>
                <div>
                  <p>{memory.text}</p>
                  <time dateTime={memory.updated_at}>
                    {new Date(memory.updated_at).toLocaleDateString(undefined, {
                      day: 'numeric',
                      month: 'short',
                      year: 'numeric',
                    })}
                  </time>
                </div>
                <button
                  type="button"
                  className="icon-button danger"
                  onClick={() => forget(memory.id)}
                  aria-label={`Forget: ${memory.text}`}
                  title="Forget this"
                >
                  <Trash2 size={16} />
                </button>
              </motion.li>
            ))}
          </AnimatePresence>
        </ul>
      )}
    </>
  )
}
