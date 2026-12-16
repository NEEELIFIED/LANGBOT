// Everything that talks to app/api.py

export type Step = {
  id: string
  name: string
  args: Record<string, unknown>
  result: string | null
  error: boolean
}

export type Grounding = { verdict: 'supported' | 'partly' | 'unsupported'; issues: string[] }

export type Message =
  | { role: 'user'; id: string; content: string; attachments: string[]; summary: string | null }
  | { role: 'assistant'; id: string; content: string; steps: Step[]; grounding: Grounding | null }

export type Thread = { id: string; title: string }

export type Info = {
  model: string
  tools: string[]
  tools_error: string | null
  index: string
  embedding_model: string
  file_types: string[]
  max_upload_mb: number
}

export type LibraryDocument = { id: number; name: string; pages: number; chunks: number }

export type MemoryKind = 'semantic' | 'procedural' | 'episodic'
export type Memory = { id: string; text: string; updated_at: string }
export type Memories = Record<MemoryKind, Memory[]>

export type ChatEvent =
  | { type: 'token'; text: string }
  | { type: 'tool_start'; id: string; name: string; args: Record<string, unknown> }
  | { type: 'tool_end'; id: string; result: string; error: boolean }
  | { type: 'checking' }
  | { type: 'error'; message: string }
  | { type: 'done' }

export type UploadEvent =
  | { type: 'progress'; done: number; total: number }
  | { type: 'added'; name: string; duplicate: boolean }
  | { type: 'error'; message: string }
  | { type: 'done' }

async function send(path: string, init?: RequestInit): Promise<Response> {
  let response: Response
  try {
    response = await fetch(path, init)
  } catch (error) {
    if ((error as Error).name === 'AbortError') throw error
    throw new Error("Can't reach the server. Check that it is running, then try again.")
  }
  if (!response.ok) {
    const body = await response.json().catch(() => null)
    const detail = typeof body?.detail === 'string' ? body.detail : null
    throw new Error(detail ?? `The server answered with an error (${response.status}).`)
  }
  return response
}

const get = <T>(path: string): Promise<T> => send(path).then((r) => r.json() as Promise<T>)

/** Read a server-sent event stream, one JSON event per "data:" line. */
async function readEvents<T>(response: Response, onEvent: (event: T) => void): Promise<void> {
  const reader = response.body!.pipeThrough(new TextDecoderStream()).getReader()
  let buffer = ''
  for (;;) {
    const { value, done } = await reader.read()
    if (done) return
    buffer += value
    const parts = buffer.split('\n\n')
    buffer = parts.pop()!
    for (const part of parts) {
      if (part.startsWith('data: ')) onEvent(JSON.parse(part.slice(6)) as T)
    }
  }
}

export const api = {
  info: () => get<Info>('/api/info'),
  threads: () => get<Thread[]>('/api/threads'),
  messages: (id: string) => get<{ messages: Message[] }>(`/api/threads/${id}`).then((t) => t.messages),
  deleteThread: (id: string) => send(`/api/threads/${id}`, { method: 'DELETE' }),
  stopReply: (id: string) => send(`/api/threads/${id}/stop`, { method: 'POST' }),
  openThread: (id: string) => send(`/api/threads/${id}/open`, { method: 'POST' }),

  async chat(
    id: string,
    body: { message?: string; attachments?: string[]; retry?: boolean },
    onEvent: (event: ChatEvent) => void,
    signal: AbortSignal,
  ) {
    const response = await send(`/api/threads/${id}/chat`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
      signal,
    })
    await readEvents(response, onEvent)
  },

  documents: () => get<LibraryDocument[]>('/api/documents'),
  deleteDocument: (id: number) => send(`/api/documents/${id}`, { method: 'DELETE' }),

  async addDocument(file: File, onEvent: (event: UploadEvent) => void) {
    const form = new FormData()
    form.append('file', file)
    const response = await send('/api/documents', { method: 'POST', body: form })
    await readEvents(response, onEvent)
  },

  memories: () => get<Memories>('/api/memories'),
  deleteMemory: (id: string) => send(`/api/memories/${encodeURIComponent(id)}`, { method: 'DELETE' }),
}
