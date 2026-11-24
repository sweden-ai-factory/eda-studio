import { useCallback } from 'react'
import { create } from 'zustand'
import { api, ApiError } from './api'
import type { RecentItem, Summary, Workspace } from './types'

export type ToastKind = 'info' | 'success' | 'error' | 'warn'
export interface Toast {
  id: number
  kind: ToastKind
  title: string
  detail?: string
  action?: { label: string; run: () => void }
}

export interface ImportState {
  path: string
  name: string
  info: any
  /** add the data to the open project, or start a new project */
  mode: 'add' | 'new'
}

interface ResultEntry {
  version: number
  data: any
  params?: any
  at: number
}

interface AppState {
  summary: Summary | null
  /** the open project: its datasets (sub-projects) and which one is active */
  workspace: Workspace | null
  recent: RecentItem[]
  booted: boolean
  theme: 'dark' | 'light'
  page: string
  toasts: Toast[]
  importing: ImportState | null
  results: Record<string, ResultEntry>
  pageState: Record<string, any>
  busy: Record<string, string | null>
  /** page ids enabled for this project (null = all) */
  enabled: string[] | null
  methodsOpen: boolean
  reportOpen: boolean
  aboutOpen: boolean
  /** guided "new project" flow: roles -> methods -> build */
  wizard: { step: 'roles' | 'methods' | 'build' } | null
  projectName: string
  setWizard: (w: { step: 'roles' | 'methods' | 'build' } | null) => void
  setProjectName: (n: string) => void
  setEnabled: (ids: string[] | null) => void
  setMethodsOpen: (v: boolean) => void
  setReportOpen: (v: boolean) => void
  setAboutOpen: (v: boolean) => void
  setSummary: (s: Summary | null) => void
  setWorkspace: (w: Workspace | null) => void
  setRecent: (r: RecentItem[]) => void
  go: (page: string) => void
  setTheme: (t: 'dark' | 'light') => void
  toast: (t: Omit<Toast, 'id'>) => number
  dismiss: (id: number) => void
  setImporting: (i: ImportState | null) => void
  setResult: (key: string, data: any, params?: any) => void
  clearResults: () => void
  setPageState: (page: string, patch: any) => void
  setBusy: (key: string, label: string | null) => void
}

let toastId = 1
export let hoveredToast: number | null = null
export const setHoveredToast = (id: number | null) => {
  hoveredToast = id
}

const DEFAULT_KEY = 'eda-default-methods'
/** Methods enabled for new datasets (user default, stored per machine). */
export function defaultEnabled(): string[] | null {
  try {
    const raw = localStorage.getItem(DEFAULT_KEY)
    return raw ? (JSON.parse(raw) as string[]) : null
  } catch {
    return null
  }
}
export function saveDefaultEnabled(ids: string[] | null) {
  try {
    if (ids) localStorage.setItem(DEFAULT_KEY, JSON.stringify(ids))
    else localStorage.removeItem(DEFAULT_KEY)
  } catch {
    /* ignore */
  }
}
export const isEnabled = (enabled: string[] | null, id: string) => !enabled || enabled.includes(id)
const savedTheme = (() => {
  try {
    const saved = localStorage.getItem('eda-theme') as 'dark' | 'light' | null
    if (saved) return saved
  } catch {
    /* storage blocked */
  }
  // until the user picks one, follow the Windows setting
  return window.matchMedia?.('(prefers-color-scheme: dark)').matches ? 'dark' : 'light'
})()
document.documentElement.dataset.theme = savedTheme

/** The part of the app a page belongs to (used for keyboard navigation and the overline). */
export function sectionOf(page: string): 'home' | 'data' | 'explore' | 'multivariate' | 'prediction' {
  if (page === 'home') return 'home'
  if (page.startsWith('explore')) return 'explore'
  if (['pca', 'cluster', 'tsne'].includes(page)) return 'multivariate'
  if (['pls', 'predict', 'forecast'].includes(page)) return 'prediction'
  return 'data'
}
document.documentElement.dataset.section = 'home'


/** Tell the desktop shell the colours of the window chrome (title bar, splash on the next start). */
export const useApp = create<AppState>((set, get) => ({
  summary: null,
  workspace: null,
  recent: [],
  booted: false,
  theme: savedTheme,
  page: 'home',
  toasts: [],
  importing: null,
  results: {},
  pageState: {},
  busy: {},
  enabled: defaultEnabled(),
  methodsOpen: false,
  reportOpen: false,
  aboutOpen: false,
  wizard: null,
  projectName: '',
  setWizard: (w) => set({ wizard: w }),
  setProjectName: (n) => set({ projectName: n }),
  setEnabled: (ids) => set({ enabled: ids }),
  setMethodsOpen: (v) => set({ methodsOpen: v }),
  setReportOpen: (v) => set({ reportOpen: v }),
  setAboutOpen: (v) => set({ aboutOpen: v }),
  setSummary: (s) => set({ summary: s }),
  setWorkspace: (w) => set({ workspace: w }),
  setRecent: (r) => set({ recent: r }),
  go: (page) => {
    // before the state change, so the new page's plots read the new section's colours
    document.documentElement.dataset.section = sectionOf(page)
    set({ page })
  },
  setTheme: (t) => {
    document.documentElement.dataset.theme = t
    try {
      localStorage.setItem('eda-theme', t)
    } catch {
      /* ignore */
    }
    set({ theme: t })
  },

  toast: (t) => {
    const id = toastId++
    set({ toasts: [...get().toasts.slice(-4), { ...t, id }] })
    const ttl = t.kind === 'error' ? 9000 : t.action ? 15000 : 4200
    const expire = () => {
      // keep notifications open while the pointer rests on them (e.g. to press Undo)
      if (hoveredToast === id) setTimeout(expire, 1500)
      else get().dismiss(id)
    }
    setTimeout(expire, ttl)
    return id
  },
  dismiss: (id) => set({ toasts: get().toasts.filter((x) => x.id !== id) }),
  setImporting: (i) => set({ importing: i }),
  setResult: (key, data, params) =>
    set({ results: { ...get().results, [key]: { version: get().summary?.version ?? -1, data, params, at: Date.now() } } }),
  clearResults: () => set({ results: {}, pageState: {} }),
  setPageState: (page, patch) => set({ pageState: { ...get().pageState, [page]: { ...(get().pageState[page] || {}), ...patch } } }),
  setBusy: (key, label) => set({ busy: { ...get().busy, [key]: label } }),
}))

export function notifyError(e: unknown) {
  if ((e as any)?.name === 'AbortError') return
  const err = e as ApiError
  useApp.getState().toast({ kind: 'error', title: err?.message || 'Something went wrong', detail: err?.hint })
}

export const notify = (title: string, detail?: string, kind: ToastKind = 'success') => useApp.getState().toast({ kind, title, detail })

/** Persisted per-page UI settings (survive navigation). */
export function usePageState<T extends object>(page: string, defaults: T): [T, (patch: Partial<T>) => void] {
  const stored = useApp((s) => s.pageState[page])
  const setPageState = useApp((s) => s.setPageState)
  const state = { ...defaults, ...(stored || {}) } as T
  const update = useCallback((patch: Partial<T>) => setPageState(page, patch), [page, setPageState])
  return [state, update]
}

/** Result cache per analysis; `stale` when the dataset settings changed since it was computed. */
export function useResult<T = any>(key: string): { data: T | null; stale: boolean; params: any } {
  const entry = useApp((s) => s.results[key])
  const version = useApp((s) => s.summary?.version)
  if (!entry) return { data: null, stale: false, params: null }
  return { data: entry.data as T, stale: version !== undefined && entry.version !== version, params: entry.params }
}

export async function refreshSummary() {
  try {
    const s = await api.get<Summary>('/dataset/summary')
    useApp.getState().setSummary(s)
    return s
  } catch (e) {
    notifyError(e)
    return null
  }
}

/** Run an async job with a busy label shown in the UI. */
export async function runBusy<T>(key: string, label: string, fn: () => Promise<T>): Promise<T | undefined> {
  const { setBusy } = useApp.getState()
  setBusy(key, label)
  try {
    return await fn()
  } catch (e) {
    notifyError(e)
    return undefined
  } finally {
    setBusy(key, null)
  }
}
