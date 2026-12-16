import { ArrowDown, Calculator, ChartLine, DatabaseZap, Download, FileText, Globe, Lightbulb, PanelLeft, Trash2 } from 'lucide-react'
import { AnimatePresence, motion } from 'motion/react'
import { useCallback, useEffect, useRef, useState } from 'react'
import { api, type Info, type LibraryDocument, type Message } from './api'
import { Composer, type Upload } from './components/Composer'
import { LibraryPanel } from './components/LibraryPanel'
import { MemoryPanel } from './components/MemoryPanel'
import { AssistantMessage, LiveReply, Unanswered, UserMessage } from './components/Messages'
import { Orb } from './components/Orb'
import { Sheet } from './components/Sheet'
import { Sidebar } from './components/Sidebar'
import { useChat } from './useChat'
import { useTheme } from './useTheme'

const SUGGESTIONS = [
  { icon: Globe, label: 'Latest AI news', prompt: 'Search the web for the latest news about AI this week and summarize the top 3 stories.' },
  { icon: ChartLine, label: 'Stock prices', prompt: 'What are the current stock prices of Apple, Microsoft and Reliance Industries?' },
  { icon: Calculator, label: 'Compound interest', prompt: 'If I invest 50,000 at 8% interest compounded yearly, how much will I have after 10 years?' },
  { icon: Lightbulb, label: 'Explain LangGraph', prompt: 'Explain how LangGraph works, in simple terms, with a short example.' },
]

const wide = () => matchMedia('(min-width: 860px)').matches

function transcript(messages: Message[]) {
  return messages
    .map((m) => {
      const files = m.role === 'user' && m.attachments.length ? ` _(attached: ${m.attachments.join(', ')})_` : ''
      return `**${m.role === 'user' ? 'You' : 'Assistant'}:** ${m.content}${files}`
    })
    .join('\n\n')
}

export function App() {
  const [info, setInfo] = useState<Info | null>(null)
  const [down, setDown] = useState<string | null>(null)
  const [documents, setDocuments] = useState<LibraryDocument[]>([])
  const [uploads, setUploads] = useState<Upload[]>([])
  const [files, setFiles] = useState<File[]>([])
  const [panel, setPanel] = useState<'memory' | 'library' | null>(null)
  const [sidebar, setSidebar] = useState(wide)
  const [toasts, setToasts] = useState<{ id: number; text: string; bad: boolean }[]>([])
  const [confirming, setConfirming] = useState(false)
  const [dragging, setDragging] = useState(false)
  const [theme, nextTheme] = useTheme()

  const toast = useCallback((text: string, bad = false) => {
    const id = Date.now() + Math.random()
    setToasts((all) => [...all, { id, text, bad }])
    setTimeout(() => setToasts((all) => all.filter((t) => t.id !== id)), bad ? 8000 : 4000)
  }, [])
  const showError = useCallback((text: string) => toast(text, true), [toast])

  const refreshDocuments = useCallback(() => {
    api.documents().then(setDocuments).catch(() => {})
  }, [])

  const chat = useChat(refreshDocuments)

  const connect = useCallback(() => {
    api
      .info()
      .then((i) => {
        setInfo(i)
        setDown(null)
        refreshDocuments()
      })
      .catch((e: Error) => setDown(e.message))
  }, [refreshDocuments])
  useEffect(connect, [connect])

  useEffect(() => setConfirming(false), [chat.threadId])

  async function addFiles(chosen: File[]) {
    const added: string[] = []
    for (const file of chosen) {
      setUploads((all) => [...all, { name: file.name, done: 0, total: 0 }])
      try {
        await api.addDocument(file, (event) => {
          if (event.type === 'progress') {
            setUploads((all) => all.map((u) => (u.name === file.name ? { ...u, done: event.done, total: event.total } : u)))
          } else if (event.type === 'added') {
            added.push(event.name)
            toast(event.duplicate ? `${event.name} is already in your library` : `Added ${event.name} to your library`)
          } else if (event.type === 'error') {
            showError(`Couldn’t add ${file.name}: ${event.message}`)
          }
        })
      } catch (error) {
        showError(`Couldn’t add ${file.name}: ${(error as Error).message}`)
      }
      setUploads((all) => all.filter((u) => u.name !== file.name))
    }
    refreshDocuments()
    return added
  }

  async function submit(text: string) {
    const id = chat.threadId
    const chosen = files
    setFiles([])
    // Add the files first, so the model can search them
    const added = chosen.length ? await addFiles(chosen) : []
    if (text) chat.send(text, added, id)
  }

  async function removeDocument(doc: LibraryDocument) {
    try {
      await api.deleteDocument(doc.id)
      toast(`Removed ${doc.name} from your library`)
    } catch (error) {
      showError((error as Error).message)
    }
    refreshDocuments()
  }

  async function deleteChat() {
    if (!confirming) return setConfirming(true)
    setConfirming(false)
    try {
      await chat.remove(chat.threadId)
      toast('Conversation deleted')
    } catch (error) {
      showError((error as Error).message)
    }
  }

  function download() {
    const url = URL.createObjectURL(new Blob([transcript(chat.messages ?? [])], { type: 'text/markdown' }))
    Object.assign(document.createElement('a'), { href: url, download: 'chat.md' }).click()
    URL.revokeObjectURL(url)
  }

  const messages = chat.messages
  const live = chat.live
  const last = messages?.at(-1)
  // The last reply never finished: it was stopped or the model failed
  const unfinished = !live && !!last && (last.role === 'user' || !last.content)
  // While it is answered again, the new reply replaces the unfinished one
  let shown = messages ?? []
  if (live && !live.question && last?.role === 'assistant') shown = shown.slice(0, -1)
  // Back in a chat that is still answering: the saved copy of this turn is already loaded
  if (live?.question && live.before !== null) {
    let seen = 0
    const at = shown.findIndex((m) => m.role === 'user' && seen++ === live.before)
    if (at >= 0) shown = shown.slice(0, at)
  }
  const empty = messages !== null && shown.length === 0 && !live && !chat.error
  const title = chat.threads.find((t) => t.id === chat.threadId)?.title ?? live?.question?.content ?? 'New chat'

  // Follow the newest text, unless the reader has scrolled up
  const scroller = useRef<HTMLDivElement>(null)
  const following = useRef(true)
  const [away, setAway] = useState(false)
  const toBottom = useCallback((behavior: ScrollBehavior = 'auto') => {
    const el = scroller.current
    el?.scrollTo({ top: el.scrollHeight, behavior })
  }, [])
  useEffect(() => {
    following.current = true
    setAway(false)
  }, [chat.threadId, live?.question?.id])
  useEffect(() => {
    if (following.current) toBottom()
  }, [messages, live, toBottom])

  if (down && !info) {
    return (
      <div className="down">
        <DatabaseZap size={32} aria-hidden />
        <h1>The assistant can’t start</h1>
        <p>{down}</p>
        <button type="button" className="button" onClick={connect}>
          Try again
        </button>
      </div>
    )
  }

  const closeOnSmall = () => {
    if (!wide()) setSidebar(false)
  }

  return (
    <div
      className={sidebar ? 'app with-sidebar' : 'app'}
      onDragOver={(e) => {
        if (!e.dataTransfer.types.includes('Files')) return
        e.preventDefault()
        setDragging(true)
      }}
      onDragLeave={(e) => {
        if (!e.currentTarget.contains(e.relatedTarget as Node)) setDragging(false)
      }}
      onDrop={(e) => {
        e.preventDefault()
        setDragging(false)
        const dropped = Array.from(e.dataTransfer.files)
        const ok = dropped.filter((f) => info?.file_types.includes(f.name.split('.').pop()!.toLowerCase()))
        if (ok.length) setFiles((all) => [...all, ...ok])
        if (ok.length < dropped.length) showError(`Only ${info?.file_types.join(', ')} files can be added.`)
      }}
    >
      <div className="backdrop" aria-hidden />

      <Sidebar
        threads={chat.threads}
        current={chat.threadId}
        busy={chat.busy}
        documents={documents.length}
        theme={theme}
        onTheme={nextTheme}
        onOpen={(id) => {
          chat.open(id)
          closeOnSmall()
        }}
        onNew={() => {
          chat.newChat()
          closeOnSmall()
        }}
        onPanel={(p) => {
          setPanel(p)
          closeOnSmall()
        }}
        onClose={() => setSidebar(false)}
      />
      {sidebar && <button type="button" className="scrim" onClick={() => setSidebar(false)} aria-label="Hide sidebar" />}

      <main className={empty ? 'stage empty-chat' : 'stage'}>
        <header className="topbar">
          {!sidebar && (
            <button type="button" className="icon-button" onClick={() => setSidebar(true)} aria-label="Show sidebar" title="Show sidebar">
              <PanelLeft size={18} />
            </button>
          )}
          {!empty && messages && (
            <>
              <h1 title={title}>{title}</h1>
              <button type="button" className="icon-button" onClick={download} aria-label="Download this conversation" title="Download">
                <Download size={17} />
              </button>
              <button
                type="button"
                className={confirming ? 'button danger' : 'icon-button'}
                onClick={deleteChat}
                onBlur={() => setConfirming(false)}
                aria-label={confirming ? 'Confirm delete' : 'Delete this conversation'}
                title="Delete"
              >
                {confirming ? 'Delete chat?' : <Trash2 size={17} />}
              </button>
            </>
          )}
        </header>

        <div
          className="scroll"
          ref={scroller}
          onScroll={(e) => {
            const el = e.currentTarget
            following.current = el.scrollHeight - el.scrollTop - el.clientHeight < 80
            setAway(!following.current)
          }}
        >
          {empty ? (
            <motion.div key={chat.threadId} className="welcome" initial={{ opacity: 0, scale: 0.96 }} animate={{ opacity: 1, scale: 1 }}>
              <Orb size={76} />
              <h1>What are we working on?</h1>
              <p>I remember what you tell me, search the web, and check answers from your documents against them.</p>
            </motion.div>
          ) : (
            <div className="column" role="log">
              {shown.map((m) =>
                m.role === 'user' ? <UserMessage key={m.id} message={m} /> : <AssistantMessage key={m.id} message={m} />,
              )}
              {live?.question && <UserMessage key={live.question.id} message={live.question} isNew />}
              {live && <LiveReply live={live} />}
              {(unfinished || (chat.error && !live)) && <Unanswered error={chat.error} onRetry={chat.retry} />}
            </div>
          )}
        </div>

        <motion.div layout="position" className="dock">
          <AnimatePresence>
            {away && !empty && (
              <motion.button
                type="button"
                className="jump glass"
                initial={{ opacity: 0, y: 6 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, y: 6 }}
                onClick={() => toBottom('smooth')}
                aria-label="Jump to the latest message"
              >
                <ArrowDown size={16} />
              </motion.button>
            )}
          </AnimatePresence>
          <Composer
            threadId={chat.threadId}
            accept={info?.file_types ?? []}
            busy={!!live}
            uploads={uploads}
            files={files}
            onFiles={setFiles}
            onSend={submit}
            onStop={chat.stop}
          />
          {!empty && <p className="disclaimer">The assistant can make mistakes. Check important facts.</p>}
        </motion.div>

        {empty && (
          <div className="suggestions">
            {SUGGESTIONS.map(({ icon: Icon, label, prompt }) => (
              <button key={label} type="button" className="suggestion" onClick={() => chat.send(prompt, [])}>
                <Icon size={15} aria-hidden /> {label}
              </button>
            ))}
          </div>
        )}
      </main>

      <AnimatePresence>
        {panel && (
          <Sheet key="sheet" title={panel === 'memory' ? 'Memory' : 'Documents'} onClose={() => setPanel(null)}>
            {panel === 'memory' ? (
              <MemoryPanel onError={showError} />
            ) : (
              <LibraryPanel info={info} documents={documents} uploads={uploads} onAdd={addFiles} onRemove={removeDocument} />
            )}
          </Sheet>
        )}
      </AnimatePresence>

      <AnimatePresence>
        {dragging && (
          <motion.div className="drop-overlay" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}>
            <FileText size={28} aria-hidden />
            <p>Drop to attach to your message</p>
          </motion.div>
        )}
      </AnimatePresence>

      <div className="toasts" role="status">
        <AnimatePresence>
          {toasts.map((t) => (
            <motion.p
              key={t.id}
              layout
              className={t.bad ? 'toast glass bad' : 'toast glass'}
              initial={{ opacity: 0, y: -10 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, x: 30 }}
            >
              {t.text}
            </motion.p>
          ))}
        </AnimatePresence>
      </div>
    </div>
  )
}
