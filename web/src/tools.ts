import {
  Brain,
  Calculator,
  ChartLine,
  FileSearch,
  FolderOpen,
  Globe,
  Search,
  Wrench,
  type LucideIcon,
} from 'lucide-react'

type Tool = { icon: LucideIcon; name: string; doing: string; done: string; detail?: string }

const TOOLS: Record<string, Tool> = {
  web_search: { icon: Globe, name: 'Web search', doing: 'Searching the web for', done: 'Searched the web for', detail: 'query' },
  calculator: { icon: Calculator, name: 'Calculator', doing: 'Calculating', done: 'Calculated', detail: 'expression' },
  get_stock_price: { icon: ChartLine, name: 'Stock prices', doing: 'Getting the stock price of', done: 'Got the stock price of', detail: 'symbol' },
  search_documents: { icon: FileSearch, name: 'Document search', doing: 'Searching your documents for', done: 'Searched your documents for', detail: 'query' },
  list_documents: { icon: FolderOpen, name: 'Document list', doing: 'Checking your library', done: 'Checked your library' },
  save_memory: { icon: Brain, name: 'Save to memory', doing: 'Saving to memory', done: 'Saved to memory', detail: 'text' },
  delete_memory: { icon: Brain, name: 'Delete a memory', doing: 'Deleting a memory', done: 'Deleted a memory' },
  search_memory: { icon: Search, name: 'Memory search', doing: 'Searching your memory for', done: 'Searched your memory for', detail: 'query' },
}

export function describeTool(name: string): Tool {
  return TOOLS[name] ?? { icon: Wrench, name: name.replaceAll('_', ' '), doing: `Using ${name}`, done: `Used ${name}` }
}

export function stepLabel(name: string, args: Record<string, unknown>, done: boolean): string {
  const tool = describeTool(name)
  const label = done ? tool.done : tool.doing
  const value = tool.detail ? String(args[tool.detail] ?? '') : ''
  return value ? `${label} “${value}”` : label
}
