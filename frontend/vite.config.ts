import { existsSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// The look comes from src/theme/<THEME>: tokens (theme.css), fonts (fonts.css), identity (Brand.tsx) and icons (public/).
// THEME=open (default) is the theme of this repository.
const theme = process.env.THEME || 'open'
const themeDir = fileURLToPath(new URL(`./src/theme/${theme}`, import.meta.url))
if (!existsSync(themeDir)) throw new Error(`Theme "${theme}" not found in src/theme/.`)

// In development the Python backend runs on :8765 (python run_eda.py --serve)
export default defineConfig({
  plugins: [react()],
  base: './',
  resolve: { alias: { '@theme': themeDir } },
  publicDir: `${themeDir}/public`,
  server: { port: 5173, proxy: { '/api': 'http://127.0.0.1:8765' } },
  build: { outDir: 'dist', emptyOutDir: true, chunkSizeWarningLimit: 6000, sourcemap: false },
})
