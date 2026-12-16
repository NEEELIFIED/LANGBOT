import { Brain, Library, Monitor, Moon, PanelLeftClose, SquarePen, Sun } from 'lucide-react'
import { motion } from 'motion/react'
import type { Thread } from '../api'
import type { Theme } from '../useTheme'
import { Orb } from './Orb'

type Props = {
  threads: Thread[]
  current: string
  busy: string[]
  documents: number
  theme: Theme
  onTheme: () => void
  onOpen: (id: string) => void
  onNew: () => void
  onPanel: (panel: 'memory' | 'library') => void
  onClose: () => void
}

const THEMES = {
  system: { icon: Monitor, label: 'Theme: same as device' },
  light: { icon: Sun, label: 'Theme: light' },
  dark: { icon: Moon, label: 'Theme: dark' },
}

export function Sidebar(props: Props) {
  const { threads, current, busy, documents, theme } = props
  const ThemeIcon = THEMES[theme].icon
  return (
    <nav className="sidebar glass" aria-label="Chats">
      <header>
        <Orb size={24} />
        <span className="brand">LANGBOT</span>
        <button type="button" className="icon-button" onClick={props.onClose} aria-label="Hide sidebar" title="Hide sidebar">
          <PanelLeftClose size={18} />
        </button>
      </header>
      <button type="button" className="new-chat" onClick={props.onNew}>
        <SquarePen size={17} aria-hidden /> New chat
      </button>

      <div className="history">
        {threads.length > 0 ? <h2>Recent chats</h2> : <p className="muted">Your chats will be listed here.</p>}
        <ul>
          {threads.map((thread) => (
            <li key={thread.id}>
              <button
                type="button"
                className="thread"
                aria-current={thread.id === current ? 'page' : undefined}
                onClick={() => props.onOpen(thread.id)}
                title={thread.title}
              >
                {thread.id === current && <motion.span layoutId="active-chat" className="thread-mark" />}
                <span className="thread-title">{thread.title}</span>
                {busy.includes(thread.id) && <span className="busy-dot" aria-label="Answering" />}
              </button>
            </li>
          ))}
        </ul>
      </div>

      <footer>
        <button type="button" onClick={() => props.onPanel('memory')}>
          <Brain size={17} aria-hidden /> Memory
        </button>
        <button type="button" onClick={() => props.onPanel('library')}>
          <Library size={17} aria-hidden /> Documents
          {documents > 0 && <span className="badge">{documents}</span>}
        </button>
        <button type="button" onClick={props.onTheme}>
          <ThemeIcon size={17} aria-hidden /> {THEMES[theme].label}
        </button>
      </footer>
    </nav>
  )
}
