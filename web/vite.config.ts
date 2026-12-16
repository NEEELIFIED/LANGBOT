import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// `npm run dev` serves the page with hot reload and passes /api on to the Python server
export default defineConfig({
  plugins: [react()],
  build: { chunkSizeWarningLimit: 600 }, // About 170 kB compressed
  server: { proxy: { '/api': process.env.API_URL ?? 'http://127.0.0.1:8000' } },
})
