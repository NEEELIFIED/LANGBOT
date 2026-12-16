import { useCallback, useEffect, useRef, useState } from 'react'
import { api, type ChatEvent, type Message, type Step, type Thread } from './api'

/** A reply while it streams. Once it ends, the saved messages replace it. */
export type Live = {
  question: Extract<Message, { role: 'user' }> | null // null when retrying
  steps: Step[]
  text: string
  checking: boolean
  before: number | null // How many questions the chat had when this one was asked
}

const newId = () =>
  Array.from(crypto.getRandomValues(new Uint8Array(5)), (b) => b.toString(16).padStart(2, '0')).join('')

const idFromUrl = () => new URLSearchParams(location.search).get('chat')

const without = <T,>(record: Record<string, T>, key: string) => {
  const { [key]: _, ...rest } = record
  return rest
}

/** The open chat, the list of chats, and replies being written (one per chat). */
export function useChat(onReplyFinished: () => void) {
  const [threadId, setThreadId] = useState(() => idFromUrl() ?? newId())
  const [threads, setThreads] = useState<Thread[]>([])
  // A new chat has nothing to load, so it can be shown right away
  const [loaded, setLoaded] = useState<{ id: string; messages: Message[] } | null>(() =>
    idFromUrl() ? null : { id: threadId, messages: [] },
  )
  const latest = useRef(loaded)
  latest.current = loaded
  const [lives, setLives] = useState<Record<string, Live>>({})
  const [errors, setErrors] = useState<Record<string, string>>({})
  const controllers = useRef(new Map<string, AbortController>())
  const current = useRef(threadId)
  current.current = threadId

  const fail = useCallback((id: string, error: unknown) => {
    setErrors((all) => ({ ...all, [id]: (error as Error).message }))
  }, [])

  const refreshThreads = useCallback(() => {
    api.threads().then(setThreads).catch(() => {}) // The open chat reports problems
  }, [])

  // Load the open chat, and summarise the ones left behind
  useEffect(() => {
    const id = threadId
    let stale = false
    api
      .messages(id)
      .then((messages) => !stale && setLoaded({ id, messages }))
      .catch((error) => {
        if (stale) return
        setLoaded({ id, messages: [] })
        fail(id, error)
      })
    api.openThread(id).catch(() => {})
    refreshThreads()
    return () => {
      stale = true
    }
  }, [threadId, fail, refreshThreads])

  useEffect(() => {
    const onBack = () => setThreadId(idFromUrl() ?? newId())
    addEventListener('popstate', onBack)
    return () => removeEventListener('popstate', onBack)
  }, [])

  const open = useCallback((id: string) => {
    if (id === current.current) return
    history.pushState(null, '', `?chat=${id}`)
    setThreadId(id)
  }, [])

  const newChat = useCallback(() => {
    const id = newId()
    history.pushState(null, '', location.pathname)
    setLoaded({ id, messages: [] })
    setThreadId(id)
  }, [])

  const run = useCallback(
    async (id: string, body: Parameters<typeof api.chat>[1], question: Live['question']) => {
      const controller = new AbortController()
      controllers.current.set(id, controller)
      setErrors((all) => without(all, id))
      const known = latest.current?.id === id ? latest.current.messages : null
      const before = known && known.filter((m) => m.role === 'user').length
      setLives((all) => ({ ...all, [id]: { question, before, steps: [], text: '', checking: false } }))
      if (idFromUrl() !== id && current.current === id) history.replaceState(null, '', `?chat=${id}`)

      const update = (change: (live: Live) => Live) =>
        setLives((all) => (all[id] ? { ...all, [id]: change(all[id]) } : all))

      const onEvent = (event: ChatEvent) => {
        switch (event.type) {
          case 'token':
            return update((l) => ({ ...l, text: l.text + event.text }))
          case 'tool_start':
            return update((l) => ({
              ...l,
              steps: [...l.steps, { id: event.id, name: event.name, args: event.args, result: null, error: false }],
            }))
          case 'tool_end':
            return update((l) => ({
              ...l,
              steps: l.steps.map((s) => (s.id === event.id ? { ...s, result: event.result, error: event.error } : s)),
            }))
          case 'checking':
            return update((l) => ({ ...l, checking: true }))
          case 'error':
            return fail(id, new Error(event.message))
        }
      }

      try {
        // The first question names the chat: show it in the list right away
        if (question) setTimeout(refreshThreads, 1500)
        await api.chat(id, body, onEvent, controller.signal)
      } catch (error) {
        if (!controller.signal.aborted) fail(id, error)
      }
      // Replace the streamed reply with what was saved, in one step so nothing flickers
      const messages = await api.messages(id).catch(() => null)
      if (controllers.current.get(id) !== controller) return
      controllers.current.delete(id)
      if (messages && current.current === id) setLoaded({ id, messages })
      setLives((all) => without(all, id))
      refreshThreads()
      onReplyFinished()
    },
    [fail, refreshThreads, onReplyFinished],
  )

  const send = useCallback(
    (text: string, attachments: string[], id = current.current) =>
      run(id, { message: text, attachments }, { role: 'user', id: `new-${Date.now()}`, content: text, attachments, summary: null }),
    [run],
  )

  const retry = useCallback(() => run(current.current, { retry: true }, null), [run])

  // The server saves what has been written so far, then the stream is dropped
  const stop = useCallback(() => {
    const id = current.current
    const controller = controllers.current.get(id)
    api
      .stopReply(id)
      .catch(() => {})
      .finally(() => controller?.abort())
  }, [])

  const remove = useCallback(
    async (id: string) => {
      await api.deleteThread(id) // The server stops a reply being written first
      controllers.current.get(id)?.abort()
      setThreads((all) => all.filter((t) => t.id !== id))
      if (id === current.current) newChat()
    },
    [newChat],
  )

  const messages = loaded?.id === threadId ? loaded.messages : null
  const live = lives[threadId] ?? null

  return {
    threadId,
    threads,
    messages,
    live,
    busy: Object.keys(lives),
    error: errors[threadId] ?? null,
    open,
    newChat,
    send,
    retry,
    stop,
    remove,
    refreshThreads,
  }
}
