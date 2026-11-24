import { useEffect, useMemo, useState } from 'react'
import { ArrowRight, FileText, Hammer, ListChecks } from 'lucide-react'
import { api } from '../../lib/api'
import { runBuild, taskFor } from '../../lib/build'
import { isEnabled, notify, useApp, useResult } from '../../lib/store'
import type { ColorEncoding } from '../../lib/types'
import { coloredScatter, layout, tokens } from '../../lib/plot'
import { pct } from '../../lib/format'
import Plot from '../../components/Plot'
import { Button, Card, Expandable, Notice, Tile } from '../../components/ui'
import { useColorEncoding } from '../multivariate/shared'
import { PAGES } from '../registry'
import './project.css'

const THUMB_CFG = { staticPlot: true }

function thumbLayout(extra: Record<string, any> = {}) {
  return layout({
    margin: { l: 8, r: 8, t: 8, b: 8 }, showlegend: false,
    xaxis: { showticklabels: false, zeroline: true, showgrid: false }, yaxis: { showticklabels: false, zeroline: true, showgrid: false },
    ...extra,
  })
}

export default function OverviewPage() {
  const summary = useApp((s) => s.summary)!
  const enabled = useApp((s) => s.enabled)
  const projectName = useApp((s) => s.projectName)
  const go = useApp((s) => s.go)
  const setMethodsOpen = useApp((s) => s.setMethodsOpen)
  const [health, setHealth] = useState<any[] | null>(null)
  useEffect(() => {
    api.get<{ findings: any[] }>('/dataset/health').then((r) => setHealth(r.findings)).catch(() => setHealth([]))
  }, [summary.data_version])
  const roles = useMemo(() => {
    const c: Record<string, number> = {}
    summary.columns.forEach((x) => (c[x.config.role] = (c[x.config.role] || 0) + 1))
    return c
  }, [summary])
  const explore = PAGES.filter((p) => p.section === 'Explore' && isEnabled(enabled, p.id))
  const models = ['pca', 'cluster', 'tsne', 'pls'].filter((id) => isEnabled(enabled, id))
  const results = useApp((s) => s.results)
  const missing = models.filter((id) => !results[id] && !taskFor(id)?.blocked(summary))
  const [building, setBuilding] = useState(false)
  const buildAll = async () => {
    setBuilding(true)
    await runBuild(missing, (id, st) => st.status === 'error' && notify(`${taskFor(id)?.label ?? id} failed`, st.detail, 'error'))
    setBuilding(false)
  }
  const openReport = () => useApp.getState().setReportOpen(true)
  // one filled button: the most useful next step
  const primary = !models.length
    ? <Button size="sm" variant="primary" icon={<ListChecks size={13} />} onClick={() => setMethodsOpen(true)}>Choose methods</Button>
    : missing.length
      ? <Button size="sm" variant="primary" icon={<Hammer size={13} />} busy={building} onClick={buildAll}>{missing.length === models.length ? 'Build all selected methods' : `Build the remaining ${missing.length}`}</Button>
      : <Button size="sm" variant="primary" icon={<FileText size={13} />} onClick={openReport} title="Detailed export of all analyses, written for an LLM to turn into a report">LLM report</Button>
  const count = (r: string, word: string) => (roles[r] ? `${roles[r]} ${word}${roles[r] > 1 ? 's' : ''}` : null)
  const nWarn = (health ?? []).filter((f) => f.level === 'warn').length
  const nTip = (health ?? []).filter((f) => f.level !== 'warn' && f.level !== 'good').length

  return (
    <>
      <div className="ov-hero">
        <Card>
          <div className="eyebrow">{projectName ? `${projectName} · dataset` : 'Dataset'}</div>
          <div style={{ fontSize: 'var(--fs-kpi)', fontWeight: 700, letterSpacing: '-0.01em', margin: '2px 0 12px' }} title={summary.name}>{summary.title}</div>
          <div className="tiles" style={{ gridTemplateColumns: 'repeat(4, minmax(0,1fr))' }}>
            <Tile hero k="Rows" v={summary.n_active_rows.toLocaleString()} s={summary.n_active_rows !== summary.n_rows ? `of ${summary.n_rows.toLocaleString()}` : 'observations'} />
            <Tile hero k="Columns" v={summary.n_cols} s={[count('id', 'ID'), count('group', 'group'), count('time', 'time column'), count('excluded', 'excluded')].filter(Boolean).join(' · ') || summary.name} />
            <Tile k="Model inputs" v={(summary.matrix.n_features ?? 0) + (summary.matrix.n_onehot ?? 0)} s={summary.config.scaling === 'uv' ? 'unit variance scaled' : summary.config.scaling} />
            <Tile k="Targets" v={roles.target || 0} s={roles.target ? 'for PLS and prediction' : 'none set'} accent={!!roles.target} />
          </div>
          <div className="row wrap" style={{ gap: 8, marginTop: 14 }}>
            <Button size="sm" onClick={() => go('setup')}>Dataset setup</Button>
            <Button size="sm" icon={<ListChecks size={13} />} onClick={() => setMethodsOpen(true)}>Methods</Button>
            {models.length > 0 && !missing.length ? null : <Button size="sm" icon={<FileText size={13} />} onClick={openReport} title="Detailed export of all analyses, written for an LLM to turn into a report">LLM report</Button>}
            <div className="spacer" />
            {primary}
          </div>
        </Card>
      </div>
      {health && (
        <Expandable
          kind={nWarn ? 'warn' : nTip ? 'info' : 'good'}
          title={nWarn || nTip ? `Data health: ${[nWarn && `${nWarn} warning${nWarn > 1 ? 's' : ''}`, nTip && `${nTip} tip${nTip > 1 ? 's' : ''}`].filter(Boolean).join(' and ')}${nWarn ? ` - ${health.find((f) => f.level === 'warn')?.title}` : ''}` : 'Data health: no problems found'}
        >
          {health.length > 0 && (
            <div className="col" style={{ gap: 8 }}>
              {health.map((f, i) => (
                <Notice key={i} kind={f.level === 'warn' ? 'warn' : f.level === 'good' ? 'good' : 'info'} title={f.title}>{f.detail && f.detail.length > 240 ? f.detail.slice(0, 240) + '…' : f.detail}</Notice>
              ))}
              <button className="linkish" style={{ alignSelf: 'flex-start' }} onClick={() => go('setup')}>Open Dataset setup</button>
            </div>
          )}
        </Expandable>
      )}

      {explore.length > 0 && (
        <Card title="Explore" sub="Interactive views - click to open">
          <div className="ov-chips">
            {explore.map((p) => (
              <button key={p.id} className="ov-chip" onClick={() => go(p.id)}>
                <span className="mt-ic">{p.icon}</span>
                {p.title}
              </button>
            ))}
          </div>
        </Card>
      )}

      {models.length > 0 && (
        <div className="ov-grid">
          {models.includes('pca') && <PCACard />}
          {models.includes('cluster') && <ClusterCard />}
          {models.includes('tsne') && <TSNECard />}
          {models.includes('pls') && <PLSCard />}
        </div>
      )}
    </>
  )
}

/* ------------------------------------------------------------------ cards */
function ModelCard({ id, title, kpis, thumb, stale }: { id: string; title: string; kpis?: React.ReactNode; thumb?: React.ReactNode; stale?: boolean }) {
  const go = useApp((s) => s.go)
  const summary = useApp((s) => s.summary)!
  const [building, setBuilding] = useState(false)
  const task = taskFor(id)
  const blocked = task?.blocked(summary)
  const build = async (e: React.MouseEvent) => {
    e.stopPropagation()
    setBuilding(true)
    await runBuild([id], (_, st) => st.status === 'error' && notify(`${title} failed`, st.detail, 'error'))
    setBuilding(false)
  }
  return (
    <Card className="ov-card" busy={building ? `Building ${title}…` : null}>
      <div onClick={() => go(id)} className="col" style={{ gap: 12 }}>
        <div className="row">
          <div className="grow">
            <div className="card-title">{title}</div>
            {stale && <div className="card-sub" style={{ color: 'var(--accent)' }}>Settings changed - rebuild on the page</div>}
          </div>
          <ArrowRight size={16} color="var(--text-3)" />
        </div>
        {thumb ? (
          <>
            <div className="ov-thumb">{thumb}</div>
            {kpis}
          </>
        ) : (
          <div className="row" style={{ gap: 10 }}>
            <span className="muted grow" style={{ fontSize: 'var(--fs-meta)' }}>{blocked ?? 'Not built yet'}</span>
            {!blocked && <Button size="sm" icon={<Hammer size={13} />} onClick={build}>Build</Button>}
          </div>
        )}
      </div>
    </Card>
  )
}

function Kpis({ items }: { items: [string, string][] }) {
  return (
    <div className="tiles" style={{ gridTemplateColumns: `repeat(${items.length}, minmax(0,1fr))` }}>
      {items.map(([k, v], i) => <Tile key={k} k={k} v={v} accent={i === 0} />)}
    </div>
  )
}

function ScatterThumb({ coords, enc, extra }: { coords: number[][]; enc: ColorEncoding | null; extra?: any[] }) {
  const theme = useApp((s) => s.theme)
  const fig = useMemo(() => {
    const x = coords.map((r) => r[0])
    const y = coords.map((r) => r[1])
    const tr = coloredScatter({ x, y, text: [], enc, size: coords.length > 3000 ? 3 : 4.5 })
    tr.forEach((t: any) => {
      t.marker.line = { width: 0 }
      if (t.marker.showscale) t.marker.showscale = false
    })
    return { data: [...tr, ...(extra ?? [])], layout: thumbLayout() }
  }, [coords, enc, theme])
  return <Plot data={fig.data} layout={fig.layout} config={THUMB_CFG} />
}

function PCACard() {
  const { data, stale } = useResult<any>('pca')
  const colorBy = useApp((s) => s.pageState.pca?.colorBy ?? null)
  const { enc } = useColorEncoding('pca', data ? colorBy : null, data ? data.version + ':' + data.summary.n_comp : null)
  const s = data?.summary
  return (
    <ModelCard
      id="pca" title="PCA" stale={stale}
      thumb={data && <ScatterThumb coords={data.scores.coords} enc={enc} />}
      kpis={s && <Kpis items={[['R²X (2 PCs)', pct(s.r2x_cum[Math.min(1, s.n_comp - 1)], 0)], ['Q²', s.q2_cum ? s.q2_cum[s.suggested - 1].toFixed(2) : '–'], ['Suggested', String(s.suggested)], ['Outliers', String(data.outliers.t2_99)]]} />}
    />
  )
}

function ClusterCard() {
  const { data, stale } = useResult<any>('cluster')
  const enc: ColorEncoding | null = data ? { type: 'categorical', name: data.column, values: data.labels, levels: data.levels } : null
  return (
    <ModelCard
      id="cluster" title="Clustering" stale={stale}
      thumb={data && <ScatterThumb coords={data.coords} enc={enc} />}
      kpis={data && <Kpis items={[['Clusters', String(data.levels.filter((l: string) => l !== 'Noise').length)], ['Silhouette', data.silhouette?.toFixed(2) ?? '–'], ['Method', data.method === 'kmeans' ? 'k-means' : data.method.toUpperCase()]]} />}
    />
  )
}

function TSNECard() {
  const { data, stale } = useResult<any>('tsne')
  const colorBy = useApp((s) => s.pageState.tsne?.colorBy ?? null)
  const { enc } = useColorEncoding('tsne', data ? colorBy : null, data ? `${data.seconds}-${data.n_used}-${data.kl}` : null)
  return (
    <ModelCard
      id="tsne" title="t-SNE" stale={stale}
      thumb={data && <ScatterThumb coords={data.coords} enc={enc} />}
      kpis={data && <Kpis items={[['Points', data.n_used.toLocaleString()], ['KL', data.kl.toFixed(2)], ['Perplexity', String(Math.round(data.perplexity))]]} />}
    />
  )
}

function PLSCard() {
  const { data, stale } = useResult<any>('pls')
  const theme = useApp((s) => s.theme)
  const thumb = useMemo(() => {
    if (!data) return null
    const t = tokens()
    const obs = data.pred.cv_observed.map((r: number[]) => r[0])
    const pred = data.pred.cv_pred.map((r: number[]) => r[0])
    const fin = [...obs, ...pred].filter((v: any) => v !== null)
    const lo = Math.min(...fin)
    const hi = Math.max(...fin)
    return (
      <Plot
        config={THUMB_CFG}
        data={[
          { type: 'scatter', mode: 'lines', x: [lo, hi], y: [lo, hi], line: { color: t.text3, dash: 'dash', width: 1 } },
          { type: 'scattergl', mode: 'markers', x: obs, y: pred, marker: { color: t.accent, size: 4, opacity: 0.6 } },
        ]}
        layout={thumbLayout()}
      />
    )
  }, [data, theme])
  const s = data?.summary
  return (
    <ModelCard
      id="pls" title={data ? `PLS · ${data.y_vars[0].name}${data.y_vars.length > 1 ? ` +${data.y_vars.length - 1}` : ''}` : 'PLS regression'} stale={stale}
      thumb={thumb}
      kpis={s && <Kpis items={[['Q²', s.q2_cum[s.n_comp - 1].toFixed(2)], ['R²Y', s.r2y_cum[s.n_comp - 1].toFixed(2)], ['Components', String(s.n_comp)]]} />}
    />
  )
}
