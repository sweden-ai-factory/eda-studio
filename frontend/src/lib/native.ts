/* Native services of the local engine: Windows open/save dialogs, writing exported files, Explorer.
   The app runs in the user's browser; the launcher's engine shows the dialogs. Without it (development
   server) the browser falls back to upload and download. */

import { notifyError } from './store'

let nativePromise: Promise<boolean> | null = null
let native = false

async function post<T>(path: string, body: unknown): Promise<T> {
  const r = await fetch(`/api/native/${path}`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) })
  const d = await r.json().catch(() => ({}))
  if (!r.ok) throw Object.assign(new Error(d.error || `Request failed (${r.status})`), { hint: d.hint })
  return d as T
}

/** Resolves once we know whether native dialogs are available; starts the tab heartbeat. */
export function desktopReady(): Promise<boolean> {
  if (!nativePromise) {
    nativePromise = fetch('/api/native/info')
      .then((r) => r.ok)
      .catch(() => false)
      .then((ok) => {
        native = ok
        if (ok) startHeartbeat()
        return ok
      })
  }
  return nativePromise
}

/** True when the app runs from the launcher (files are opened and saved with Windows dialogs). */
export const isDesktop = () => native

/* The launcher stops the engine a little while after the last tab is closed. */
function startHeartbeat() {
  const tab = Math.random().toString(36).slice(2)
  const beat = () => post('heartbeat', { tab }).catch(() => undefined)
  beat()
  setInterval(beat, 20000)
  window.addEventListener('pagehide', () => navigator.sendBeacon('/api/native/closing', new Blob([JSON.stringify({ tab })], { type: 'application/json' })))
  window.addEventListener('pageshow', (e) => e.persisted && beat())
}

export type FileKind = 'data' | 'project' | 'any'
export type SaveKind = 'project' | 'csv' | 'png' | 'svg' | 'html' | 'md' | 'json'

/** Native "open file" dialog; returns a path or null. Without the launcher: null (use upload instead). */
export async function openFileDialog(kind: FileKind = 'data'): Promise<string | null> {
  if (!(await desktopReady())) return null
  return dialog('open', { kind })
}

export async function saveFileDialog(defaultName: string, kind: SaveKind): Promise<string | null> {
  if (!(await desktopReady())) return defaultName // browser: we download instead
  return dialog('save', { default_name: defaultName, kind })
}

/** A dialog that cannot open (e.g. one is already open behind the browser) is reported, not thrown. */
async function dialog(which: 'open' | 'save', body: unknown): Promise<string | null> {
  try {
    return (await post<{ path: string | null }>(which, body)).path
  } catch (e) {
    notifyError(e)
    return null
  }
}

/** Save text or a data URL to disk with a native save dialog (or a browser download). */
export async function saveContent(defaultName: string, content: string, kind: Exclude<SaveKind, 'project'>): Promise<string | null> {
  if (await desktopReady()) {
    const path = await saveFileDialog(defaultName, kind)
    if (!path) return null
    const isDataUrl = content.startsWith('data:')
    await post('write', { path, payload: isDataUrl ? content.split(',', 2)[1] : content, encoding: isDataUrl ? 'base64' : 'text' })
    return path
  }
  const a = document.createElement('a')
  a.href = content.startsWith('data:') ? content : URL.createObjectURL(new Blob([content], { type: kind === 'json' ? 'application/json' : kind === 'md' ? 'text/markdown' : 'text/plain' }))
  a.download = defaultName
  document.body.appendChild(a)
  a.click()
  a.remove()
  return defaultName
}

export async function revealInExplorer(path: string) {
  if (await desktopReady()) await post('reveal', { path }).catch(() => undefined)
}

export function pickFileInBrowser(accept: string): Promise<File | null> {
  return new Promise((resolve) => {
    const input = document.createElement('input')
    input.type = 'file'
    input.accept = accept
    input.onchange = () => resolve(input.files?.[0] ?? null)
    input.oncancel = () => resolve(null)
    input.click()
  })
}
