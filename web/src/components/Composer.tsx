import { ArrowUp, FileText, LoaderCircle, Paperclip, Square, X } from 'lucide-react'
import { AnimatePresence, motion } from 'motion/react'
import { useEffect, useLayoutEffect, useRef, useState } from 'react'

export type Upload = { name: string; done: number; total: number }

type Props = {
  threadId: string
  accept: string[]
  busy: boolean
  uploads: Upload[]
  files: File[]
  onFiles: (files: File[]) => void
  onSend: (text: string) => void
  onStop: () => void
}

export function Composer({ threadId, accept, busy, uploads, files, onFiles, onSend, onStop }: Props) {
  const [text, setText] = useState('')
  const box = useRef<HTMLTextAreaElement>(null)
  const picker = useRef<HTMLInputElement>(null)
  const uploading = uploads.length > 0
  const ready = !busy && !uploading && (text.trim().length > 0 || files.length > 0)

  // Grow with the text, up to the height set in CSS
  useLayoutEffect(() => {
    const el = box.current!
    el.style.height = '0'
    el.style.height = `${el.scrollHeight}px`
  }, [text])

  useEffect(() => {
    if (matchMedia('(pointer: fine)').matches) box.current?.focus() // Not on phones: it opens the keyboard
  }, [threadId])

  function submit() {
    if (!ready) return
    onSend(text.trim())
    setText('')
  }

  return (
    <form
      className="composer glass"
      onSubmit={(e) => {
        e.preventDefault()
        submit()
      }}
    >
      <AnimatePresence>
        {(files.length > 0 || uploading) && (
          <motion.div className="chips" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}>
            {files.map((file, i) => (
              <span className="chip" key={`${file.name}-${i}`}>
                <FileText size={14} aria-hidden />
                {file.name}
                <button
                  type="button"
                  onClick={() => onFiles(files.filter((_, j) => j !== i))}
                  aria-label={`Remove ${file.name}`}
                >
                  <X size={13} />
                </button>
              </span>
            ))}
            {uploads.map((u) => (
              <span className="chip" key={u.name} role="status">
                <LoaderCircle size={14} className="spin" aria-hidden />
                {u.total ? `Reading ${u.name}: ${u.done} of ${u.total} parts` : `Reading ${u.name}`}
              </span>
            ))}
          </motion.div>
        )}
      </AnimatePresence>
      <textarea
        ref={box}
        rows={1}
        value={text}
        maxLength={8000}
        placeholder="Ask anything"
        aria-label="Message"
        onChange={(e) => setText(e.target.value)}
        onKeyDown={(e) => {
          if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) {
            e.preventDefault()
            submit()
          }
        }}
      />
      <div className="composer-row">
        <input
          ref={picker}
          type="file"
          multiple
          hidden
          accept={accept.map((t) => `.${t}`).join(',')}
          onChange={(e) => {
            onFiles([...files, ...Array.from(e.target.files ?? [])])
            e.target.value = ''
          }}
        />
        <button
          type="button"
          className="icon-button"
          onClick={() => picker.current?.click()}
          aria-label="Attach documents"
          title="Attach PDFs or text files"
        >
          <Paperclip size={18} />
        </button>
        {text.length > 7000 && <span className="count">{8000 - text.length} characters left</span>}
        {busy ? (
          <button type="button" key="stop" className="send" onClick={onStop} aria-label="Stop answering" title="Stop">
            <Square size={13} fill="currentColor" />
          </button>
        ) : (
          <motion.button
            type="submit"
            key="send"
            className="send"
            disabled={!ready}
            whileTap={{ scale: 0.9 }}
            aria-label="Send message"
          >
            <ArrowUp size={18} />
          </motion.button>
        )}
      </div>
    </form>
  )
}
