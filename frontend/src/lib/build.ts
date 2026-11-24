/* "Build my analysis": runs the heavier methods a project has enabled, with
 * sensible defaults, so every page opens with results already there.
 * To make a new module buildable, add a BuildTask here. */
import { api } from './api'
import { useApp } from './store'
import type { Summary } from './types'

export interface BuildTask {
  id: string // page id in the registry
  label: string
  /** why it cannot run for this dataset (null = ok) */
  blocked: (s: Summary) => string | null
  run: () => Promise<string> // returns a one-line result summary
}

const needsMatrix = (s: Summary) => (s.matrix.ok ? null : s.matrix.error ?? 'Not enough numeric features')
const firstGroup = (s: Summary) => s.columns.find((c) => c.config.role === 'group')?.name ?? null
const pct = (v: number) => `${(v * 100).toFixed(0)}%`

export const BUILD_TASKS: BuildTask[] = [
  {
    id: 'explore:stats',
    label: 'Summary statistics',
    blocked: () => null,
    run: async () => {
      const d = await api.get<any>('/univariate/stats?transformed=false')
      return `${d.numeric.length} numeric · ${d.categorical.length} categorical columns`
    },
  },
  {
    id: 'pca',
    label: 'Principal component analysis',
    blocked: needsMatrix,
    run: async () => {
      const d = await api.post<any>('/pca/run', { n_comp: null, cv: true })
      const st = useApp.getState()
      st.setResult('pca', d)
      const s = st.summary!
      if (!st.pageState.pca?.colorBy) st.setPageState('pca', { colorBy: firstGroup(s) })
      const A = d.summary.suggested
      return `${A} component${A > 1 ? 's' : ''} suggested · R²X ${pct(d.summary.r2x_cum[A - 1])}${d.summary.q2_cum ? ` · Q² ${d.summary.q2_cum[A - 1].toFixed(2)}` : ''}`
    },
  },
  {
    id: 'cluster',
    label: 'k-means clustering',
    blocked: needsMatrix,
    run: async () => {
      const st = useApp.getState()
      const pc = st.pageState.cluster ?? {}
      const cfg = { n_pcs: pc.nPcs ?? 3, space: pc.space ?? 'pcs' }
      let d = await api.post<any>('/cluster/kmeans', { ...cfg, k: 3, scan: true })
      const best = d.scan?.best_k
      if (best && best !== 3) d = await api.post<any>('/cluster/kmeans', { ...cfg, k: best, scan: true })
      st.setResult('cluster', d)
      st.setSummary(d.summary)
      st.setPageState('cluster', { method: 'kmeans', k: d.k, colorBy: d.column })
      return `${d.k} clusters (best silhouette ${d.silhouette?.toFixed(2) ?? '–'})`
    },
  },
  {
    id: 'tsne',
    label: 't-SNE map',
    blocked: needsMatrix,
    run: async () => {
      const d = await api.post<any>('/tsne/run', { input: 'pcs', n_pcs: 10, perplexity: 30, max_rows: 5000, seed: 0 })
      const st = useApp.getState()
      st.setResult('tsne', d)
      if (!st.pageState.tsne?.colorBy) st.setPageState('tsne', { colorBy: firstGroup(st.summary!) })
      return `${d.n_used.toLocaleString()} points in ${d.seconds}s`
    },
  },
  {
    id: 'pls',
    label: 'PLS regression',
    blocked: (s) => (!s.columns.some((c) => c.config.role === 'target') ? 'Needs at least one Target column' : needsMatrix(s)),
    run: async () => {
      const d = await api.post<any>('/pls/run', { targets: null, n_comp: null })
      useApp.getState().setResult('pls', d)
      const q2 = d.summary.q2_cum[d.summary.n_comp - 1]
      return `${d.summary.n_comp} component${d.summary.n_comp > 1 ? 's' : ''} · Q² ${q2.toFixed(2)} for ${d.y_vars.length} target${d.y_vars.length > 1 ? 's' : ''}`
    },
  },
]

export const taskFor = (id: string) => BUILD_TASKS.find((t) => t.id === id)

export type TaskState = { status: 'pending' | 'running' | 'done' | 'error' | 'skipped'; detail?: string; seconds?: number }

/** Run the tasks for the given page ids in order, reporting progress. */
export async function runBuild(ids: string[], onUpdate: (id: string, st: TaskState) => void) {
  for (const t of BUILD_TASKS) {
    if (!ids.includes(t.id)) continue
    const s = useApp.getState().summary
    if (!s) return
    const blocked = t.blocked(s)
    if (blocked) {
      onUpdate(t.id, { status: 'skipped', detail: blocked })
      continue
    }
    onUpdate(t.id, { status: 'running' })
    const t0 = performance.now()
    try {
      const detail = await t.run()
      onUpdate(t.id, { status: 'done', detail, seconds: (performance.now() - t0) / 1000 })
    } catch (e: any) {
      if (e?.name === 'AbortError') onUpdate(t.id, { status: 'skipped', detail: 'Another dataset was opened' })
      else onUpdate(t.id, { status: 'error', detail: e?.message ?? String(e) })
    }
  }
}
