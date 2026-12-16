import { FileText, Trash2, Upload as UploadIcon } from 'lucide-react'
import { AnimatePresence, motion } from 'motion/react'
import { useRef } from 'react'
import type { Info, LibraryDocument } from '../api'
import { describeTool } from '../tools'
import type { Upload } from './Composer'

type Props = {
  info: Info | null
  documents: LibraryDocument[]
  uploads: Upload[]
  onAdd: (files: File[]) => void
  onRemove: (document: LibraryDocument) => void
}

export function LibraryPanel({ info, documents, uploads, onAdd, onRemove }: Props) {
  const picker = useRef<HTMLInputElement>(null)
  return (
    <>
      <p className="muted">The assistant can search these in any chat and checks its answers against them.</p>
      <input
        ref={picker}
        type="file"
        multiple
        hidden
        accept={info?.file_types.map((t) => `.${t}`).join(',')}
        onChange={(e) => {
          onAdd(Array.from(e.target.files ?? []))
          e.target.value = ''
        }}
      />
      <button type="button" className="drop" onClick={() => picker.current?.click()}>
        <UploadIcon size={20} aria-hidden />
        <span>Add PDF or text files</span>
        {info && <small>Up to {info.max_upload_mb} MB each</small>}
      </button>
      {uploads.map((u) => (
        <p className="muted shimmer" key={u.name} role="status">
          {u.total ? `Reading ${u.name}: ${u.done} of ${u.total} parts` : `Reading ${u.name}`}
        </p>
      ))}
      {documents.length === 0 ? (
        <p className="empty">No documents yet.</p>
      ) : (
        <ul className="rows">
          <AnimatePresence initial={false}>
            {documents.map((doc) => (
              <motion.li key={doc.id} layout exit={{ opacity: 0, x: 40 }}>
                <FileText size={18} aria-hidden />
                <div>
                  <p>{doc.name}</p>
                  <small>
                    {doc.pages > 0 && `${doc.pages} pages, `}
                    {doc.chunks} searchable parts
                  </small>
                </div>
                <button
                  type="button"
                  className="icon-button danger"
                  onClick={() => onRemove(doc)}
                  aria-label={`Remove ${doc.name}`}
                  title="Remove from library"
                >
                  <Trash2 size={16} />
                </button>
              </motion.li>
            ))}
          </AnimatePresence>
        </ul>
      )}

      {info && (
        <section className="about">
          <h3>What’s running</h3>
          <dl>
            <dt>Model</dt>
            <dd>{info.model}</dd>
            <dt>Document index</dt>
            <dd>
              FAISS {info.index} with {info.embedding_model.replace('models/', '')}
            </dd>
          </dl>
          {info.tools.length > 0 ? (
            <div className="chips">
              {info.tools.map((name) => {
                const { icon: Icon, name: label } = describeTool(name)
                return (
                  <span className="chip" key={name}>
                    <Icon size={14} aria-hidden />
                    {label}
                  </span>
                )
              })}
            </div>
          ) : (
            <p className="empty">Tools aren’t available: {info.tools_error ?? 'none were loaded.'}</p>
          )}
        </section>
      )}
    </>
  )
}
