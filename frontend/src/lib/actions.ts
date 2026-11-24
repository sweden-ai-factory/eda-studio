import { api, apiDataset, setApiDataset } from './api'
import { isDesktop, openFileDialog, pickFileInBrowser, saveFileDialog } from './native'
import { defaultEnabled, notify, notifyError, runBusy, useApp } from './store'
import type { ColumnConfig, GlobalConfig, RecentItem, Summary, Workspace } from './types'

const DATA_ACCEPT = '.csv,.tsv,.txt,.dat,.tab,.xlsx,.xlsm,.xls,.edaproj'

const baseName = (n: string) => n.replace(/\.[^.]+$/, '').replace(/[_-]+/g, ' ').trim()

type LoadResponse = Summary & { workspace?: Workspace; ui?: any }
type Mode = 'add' | 'new'

/* ---------------------------------------------------------------- datasets of a project (sub-projects)
   Each dataset keeps its own results, page settings, open page and chosen methods. The active dataset's state lives
   in the store; the others are stashed here (instant switching) and mirrored to the backend (reloads, project files). */
interface DatasetState {
  results: any
  pageState: any
  page: string
  enabled: string[] | null
}
const stash = new Map<string, DatasetState>()
const isHubPage = (p: string) => p === 'home' || p === 'project'

function activeUi() {
  const st = useApp.getState()
  const saved = stash.get(apiDataset() ?? '')
  const page = isHubPage(st.page) ? saved?.page ?? 'overview' : st.page
  return { page, pageState: st.pageState, enabled: st.enabled }
}

/** Remember the active dataset's state before another dataset becomes active. */
function stashActive() {
  const st = useApp.getState()
  const id = apiDataset()
  if (!id || !st.summary) return
  const ui = activeUi()
  stash.set(id, { ...ui, results: st.results })
  api.put('/dataset/ui', { ui }).catch(() => undefined)
}

/** Make a loaded / activated dataset the active one and restore its state. */
function enter(res: LoadResponse, opts: { page?: string; wizard?: boolean; fresh?: boolean } = {}) {
  const st = useApp.getState()
  setApiDataset(res.id)
  const saved = opts.fresh ? undefined : stash.get(res.id)
  const ui = res.ui || {}
  const { workspace, ui: _ui, ...summary } = res
  useApp.setState({
    summary: summary as Summary,
    workspace: workspace ?? st.workspace,
    results: saved?.results ?? {},
    pageState: saved?.pageState ?? ui.pageState ?? {},
    enabled: saved ? saved.enabled : 'enabled' in ui ? ui.enabled : defaultEnabled(),
    wizard: opts.wizard ? { step: 'roles' } : null,
    methodsOpen: false,
    reportOpen: false,
  })
  st.go(opts.page ?? saved?.page ?? ui.page ?? 'overview')
}

/** New data: starts a new project, or (mode 'add') becomes another dataset of the open project; then the wizard. */
function afterLoad(res: LoadResponse, mode: Mode) {
  const st = useApp.getState()
  if (mode === 'add') stashActive()
  else {
    stash.clear()
    st.setProjectName(res.workspace?.name || baseName(res.name))
  }
  enter(res, { page: 'setup', wizard: true, fresh: true })
  api.get<RecentItem[]>('/dataset/recent').then(st.setRecent).catch(() => undefined)
}

/** Open another dataset of the project (restores its page, settings and results). */
export async function switchDataset(id: string, page?: string) {
  const st = useApp.getState()
  if (id === apiDataset() && st.summary) {
    st.setWizard(null)
    st.go(page ?? (isHubPage(st.page) ? stash.get(id)?.page ?? 'overview' : st.page))
    return
  }
  if (Object.values(st.busy).some(Boolean)) {
    notify('Please wait a moment', 'An analysis is still running in this dataset.', 'warn')
    return
  }
  stashActive()
  const res = await runBusy('app', 'Opening dataset…', () => api.post<LoadResponse>('/dataset/workspace/activate', { id }))
  if (res) enter(res, { page })
}

/** The project start screen with all datasets. */
export function goProjectHome() {
  const st = useApp.getState()
  const id = apiDataset()
  if (id && st.summary && !isHubPage(st.page)) stash.set(id, { ...activeUi(), results: st.results })
  st.setWizard(null)
  st.go('project')
}

/** Add a data file to the open project. */
export async function addDataset() {
  if (isDesktop()) {
    const path = await openFileDialog('data')
    if (path) await beginImport(path, undefined, 'add')
    return
  }
  const file = await pickFileInBrowser(DATA_ACCEPT.replace(',.edaproj', ''))
  if (file) await importFile(file, 'add')
}

export async function duplicateDataset(id: string) {
  if (id === apiDataset()) await api.put('/dataset/ui', { ui: activeUi() }).catch(() => undefined) // the copy starts with the current settings
  const res = await runBusy('app', 'Duplicating…', () => api.post<Workspace & { new_id: string }>(`/dataset/workspace/datasets/${id}/duplicate`, {}))
  if (!res) return
  useApp.getState().setWorkspace(res)
  const copy = res.datasets.find((d) => d.id === res.new_id)
  useApp.getState().toast({
    kind: 'success',
    title: `Created “${copy?.title}”`,
    detail: 'Same data and settings - change its pre-processing or methods independently.',
    action: { label: 'Open it', run: () => switchDataset(res.new_id) },
  })
}

export async function renameDataset(id: string, title: string): Promise<boolean> {
  try {
    const ws = await api.put<Workspace>(`/dataset/workspace/datasets/${id}`, { title })
    const st = useApp.getState()
    st.setWorkspace(ws)
    if (st.summary?.id === id) st.setSummary({ ...st.summary, title: ws.datasets.find((d) => d.id === id)?.title ?? title })
    return true
  } catch (e) {
    notifyError(e)
    return false
  }
}

export async function removeDataset(id: string) {
  const res = await runBusy('app', 'Removing dataset…', () => api.del<Workspace & { loaded: boolean }>(`/dataset/workspace/datasets/${id}`))
  if (!res) return
  stash.delete(id)
  if (!res.loaded || !res.active) return resetToHome()
  const st = useApp.getState()
  st.setWorkspace(res)
  if (id === apiDataset()) {
    const onHub = isHubPage(st.page)
    const act = await runBusy('app', 'Opening dataset…', () => api.post<LoadResponse>('/dataset/workspace/activate', { id: res.active }))
    if (act) enter(act, onHub ? { page: 'project' } : {})
  }
}

/** Refresh the dataset list (the cards show counts that change with the settings). */
export async function refreshWorkspace() {
  try {
    const ws = await api.get<Workspace & { loaded: boolean }>('/dataset/workspace')
    if (ws.loaded) useApp.getState().setWorkspace(ws)
  } catch {
    /* ignore */
  }
}

/** Apply column and/or global config changes (optimistic UI, then server truth). */
export async function pushConfig(columns: Record<string, ColumnConfig> | null, global: Partial<GlobalConfig> = {}) {
  const st = useApp.getState()
  const summary = st.summary
  if (!summary) return
  const cols = columns ?? (Object.fromEntries(summary.columns.map((c) => [c.name, c.config])) as Record<string, ColumnConfig>)
  st.setSummary({
    ...summary,
    config: { ...summary.config, ...global },
    columns: summary.columns.map((c) => ({ ...c, config: cols[c.name] ?? c.config })),
  })
  try {
    const s = await api.put<Summary>('/dataset/config', { config: { ...summary.config, ...global, columns: cols } })
    useApp.getState().setSummary(s)
    s.warnings.forEach((w) => useApp.getState().toast({ kind: 'warn', title: 'Heads-up', detail: w }))
  } catch (e) {
    notifyError(e)
    api.get<Summary>('/dataset/summary').then(useApp.getState().setSummary).catch(() => undefined)
  }
}

/** Start the import flow for a file path (sniff -> import dialog). */
export async function beginImport(path: string, displayName?: string, mode: Mode = 'new') {
  if (path.toLowerCase().endsWith('.edaproj')) return openProjectPath(path)
  await runBusy('app', 'Reading file…', async () => {
    const info = await api.post<any>('/dataset/sniff', { path })
    useApp.getState().setImporting({ path, name: displayName || info.name, info, mode })
  })
}

/** Upload + import (browser file picker, drag & drop). With a project open, dropped data is added to it by default. */
export async function importFile(file: File, mode?: Mode) {
  const m: Mode = mode ?? (useApp.getState().summary ? 'add' : 'new')
  await runBusy('app', `Uploading ${file.name}…`, async () => {
    const up = await api.upload<{ path: string; name: string }>('/dataset/upload', file)
    if (file.name.toLowerCase().endsWith('.edaproj')) return openProjectPath(up.path)
    const info = await api.post<any>('/dataset/sniff', { path: up.path })
    useApp.getState().setImporting({ path: up.path, name: up.name, info, mode: m })
  })
}

export async function openData() {
  if (isDesktop()) {
    const path = await openFileDialog('any')
    if (path) await beginImport(path)
    return
  }
  const file = await pickFileInBrowser(DATA_ACCEPT)
  if (file) await importFile(file)
}

export async function loadWithOptions(path: string, options: any, mode: Mode = 'new', title?: string) {
  const add = mode === 'add' && !!useApp.getState().summary
  const s = await runBusy('app', 'Importing data…', () => api.post<LoadResponse>('/dataset/load', { path, options, add, title: title || null }))
  if (s) {
    useApp.getState().setImporting(null)
    afterLoad(s, add ? 'add' : 'new')
  }
}

export async function loadDemo(mode: Mode = 'new') {
  const add = mode === 'add' && !!useApp.getState().summary
  const s = await runBusy('app', 'Loading demo dataset…', () => api.post<LoadResponse>('/dataset/demo', { add }))
  if (s) afterLoad(s, add ? 'add' : 'new')
}

/** Open a project: its start screen lists the datasets to choose from. */
export async function openProjectPath(path: string) {
  const res = await runBusy('app', 'Opening project…', () => api.post<LoadResponse>('/dataset/project/open', { path }))
  if (res) {
    stash.clear()
    useApp.getState().setProjectName(res.workspace?.name || baseName(res.name))
    enter(res, { page: 'project' })
    api.get<RecentItem[]>('/dataset/recent').then(useApp.getState().setRecent).catch(() => undefined)
  }
}

/** Restore the open project after a UI reload. */
export function resumeProject(res: LoadResponse) {
  useApp.getState().setProjectName(res.workspace?.name || baseName(res.name))
  enter(res)
}

export async function openProject() {
  if (isDesktop()) {
    const p = await openFileDialog('project')
    if (p) await openProjectPath(p)
  } else {
    const f = await pickFileInBrowser('.edaproj')
    if (f) await importFile(f)
  }
}

export async function saveProject(saveAs = false) {
  const st = useApp.getState()
  const s = st.summary
  if (!s) return
  let path = !saveAs ? st.workspace?.path ?? undefined : undefined
  if (!path) {
    const base = st.projectName || baseName(s.name)
    path = (await saveFileDialog(`${base}.edaproj`, 'project')) || undefined
  }
  if (!path) return
  if (!isDesktop()) {
    notify('Saving projects needs EDA Studio itself', 'Start EDA Studio from its shortcut to save project files.', 'warn')
    return
  }
  const res = await runBusy('app', 'Saving project…', () =>
    api.post<{ path: string; workspace: Workspace }>('/dataset/project/save', { path, ui: activeUi() }),
  )
  if (res) {
    const cur = useApp.getState()
    cur.setWorkspace(res.workspace)
    if (cur.summary) cur.setSummary({ ...cur.summary, source: { ...cur.summary.source, project: res.path } })
    const n = res.workspace.datasets.length
    notify('Project saved', `${n} dataset${n === 1 ? '' : 's'} → ${res.path}`)
  }
}

export async function exportProcessed() {
  const s = useApp.getState().summary
  if (!s) return
  const path = await saveFileDialog(`${s.name.replace(/\.[^.]+$/, '')}_processed.csv`, 'csv')
  if (!path || !isDesktop()) {
    if (!isDesktop()) notify('Export needs EDA Studio itself', 'Start EDA Studio from its shortcut to export files.', 'warn')
    return
  }
  const res = await runBusy('app', 'Exporting…', () => api.post<{ path: string; rows: number; n_outlier_rules: number }>('/dataset/export', { path }))
  if (res) {
    const rules = res.n_outlier_rules ? `, outlier rules applied to ${res.n_outlier_rules} variable${res.n_outlier_rules === 1 ? '' : 's'}` : ''
    notify('Data exported', `${res.rows.toLocaleString()} rows (row filters${rules}) → ${res.path}`)
  }
}

function resetToHome() {
  stash.clear()
  setApiDataset(null)
  const st = useApp.getState()
  st.clearResults()
  useApp.setState({ summary: null, workspace: null, wizard: null })
  st.go('home')
  api.get<RecentItem[]>('/dataset/recent').then(st.setRecent).catch(() => undefined)
}

/** Close the project (all datasets). */
export async function closeDataset() {
  try {
    await api.post('/dataset/close')
    resetToHome()
  } catch (e) {
    notifyError(e)
  }
}


/* ---------------------------------------------------------------- excluding observations */
type ExcludeBody = { rows?: number[]; selection?: string; pca?: 't2' | 'dmodx' | 'either'; alpha?: number }

/** Exclude observations from every analysis; the toast offers an exact undo. */
export async function excludeRows(body: ExcludeBody) {
  const res = await runBusy('app', 'Excluding observations…', () => api.post<Summary & { message: string; added_rows: number[] }>('/dataset/rows/exclude', body))
  if (!res) return
  const st = useApp.getState()
  st.setSummary(res)
  const added = res.added_rows ?? []
  st.toast({
    kind: 'success',
    title: res.message,
    detail: 'Models are marked for refitting. Restore excluded observations any time in Dataset setup.',
    action: added.length ? { label: 'Undo', run: () => includeRows(added) } : undefined,
  })
}

export async function includeRows(rows: number[]) {
  const res = await runBusy('app', 'Restoring…', () => api.post<Summary & { message: string }>('/dataset/rows/include', { rows }))
  if (res) {
    useApp.getState().setSummary(res)
    notify(res.message)
  }
}

export async function restoreAllRows() {
  const res = await runBusy('app', 'Restoring…', () => api.post<Summary & { message: string }>('/dataset/rows/restore'))
  if (res) {
    useApp.getState().setSummary(res)
    notify(res.message)
  }
}
