import '@fontsource-variable/schibsted-grotesk'
import '@fontsource-variable/jetbrains-mono'
import { MotionConfig } from 'motion/react'
import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import { App } from './App'
import './styles/base.css'
import './styles/layout.css'
import './styles/chat.css'
import './styles/panels.css'

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <MotionConfig reducedMotion="user" transition={{ type: 'spring', bounce: 0.14, visualDuration: 0.35 }}>
      <App />
    </MotionConfig>
  </StrictMode>,
)
