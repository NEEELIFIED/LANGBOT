import { Check, Copy } from 'lucide-react'
import { memo, useRef, useState, type ComponentProps, type ReactNode } from 'react'
import ReactMarkdown, { type Components } from 'react-markdown'
import remarkGfm from 'remark-gfm'

export function CopyButton({ text, label }: { text: () => string; label: string }) {
  const [copied, setCopied] = useState(false)
  async function copy() {
    // Browsers only allow copying on localhost and https pages
    if (!navigator.clipboard) return
    await navigator.clipboard.writeText(text())
    setCopied(true)
    setTimeout(() => setCopied(false), 1600)
  }
  return (
    <button type="button" className="icon-button small" onClick={copy} aria-label={copied ? 'Copied' : label} title={label}>
      {copied ? <Check size={15} /> : <Copy size={15} />}
    </button>
  )
}

function CodeBlock({ children }: ComponentProps<'pre'>) {
  const ref = useRef<HTMLPreElement>(null)
  return (
    <div className="code-block">
      <pre ref={ref}>{children}</pre>
      <CopyButton label="Copy code" text={() => ref.current?.textContent ?? ''} />
    </div>
  )
}

const link = (href: string | undefined, children: ReactNode) => (
  <a href={href} target="_blank" rel="noopener noreferrer">
    {children}
  </a>
)

const components: Components = {
  a: ({ href, children }) => link(href, children),
  // Never load pictures on their own: an address from a web page or document
  // could be written to leak what is in the chat. Show a link instead.
  img: ({ src, alt }) => link(typeof src === 'string' ? src : undefined, alt || 'image'),
  pre: CodeBlock,
  table: ({ children }) => (
    <div className="table-scroll">
      <table>{children}</table>
    </div>
  ),
}

export const Markdown = memo(function Markdown({ text }: { text: string }) {
  return (
    <ReactMarkdown remarkPlugins={[remarkGfm]} components={components}>
      {text}
    </ReactMarkdown>
  )
})
