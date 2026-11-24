import { useMemo } from 'react'
import { usePageState, useApp } from '../../lib/store'
import { layout, levelColors, sequentialScale, tokens, MUTED_LEVELS } from '../../lib/plot'
import Plot from '../../components/Plot'
import { Card, Notice, Segmented } from '../../components/ui'
import { ColorBySelect, useAnalysis } from '../common'
import type { ExploreState } from './ExplorePage'

export default function PairsView({ st }: { st: ExploreState }) {
  const theme = useApp((s) => s.theme)
  const [cfg, setCfg] = usePageState('explore.pairs', { color: null as string | null, n: 2500 })
  const body = st.pairVars.length >= 2 ? { columns: st.pairVars, color: cfg.color, max_points: cfg.n, transformed: st.transformed } : null
  const { data, loading, error } = useAnalysis<any>('/univariate/pairs', body, { debounce: 250 })

  const fig = useMemo(() => {
    if (!data) return null
    const t = tokens()
    const n = data.dims.length
    const size = n > 6 ? 3 : 4
    const axisCommon = { showgrid: true, zeroline: false, tickfont: { size: 9 } }
    const mkDims = (idx: number[] | null) => data.dims.map((d: any) => ({ label: d.name, values: idx ? idx.map((i) => d.values[i]) : d.values }))
    const traces: any[] = []
    const enc = data.color
    const common = { type: 'splom', showupperhalf: false, diagonal: { visible: false }, hovertemplate: '%{xaxis.title.text}: %{x:.4g}<br>%{yaxis.title.text}: %{y:.4g}<extra></extra>' }
    if (enc?.type === 'categorical') {
      const colors = levelColors(enc.levels, enc.colors)
      const groups: Record<string, number[]> = {}
      enc.values.forEach((v: string, i: number) => (groups[v] ||= []).push(i))
      for (const lv of enc.levels) {
        if (!groups[lv]) continue
        traces.push({ ...common, name: lv, dimensions: mkDims(groups[lv]), marker: { color: colors[lv], size, opacity: MUTED_LEVELS.has(lv) ? 0.35 : 0.7, line: { width: 0 } } })
      }
    } else {
      traces.push({
        ...common, name: 'Observations', dimensions: mkDims(null), showlegend: false,
        marker: enc ? { color: enc.values, colorscale: sequentialScale(), size, opacity: 0.75, showscale: true, colorbar: { thickness: 10, outlinewidth: 0, title: { text: enc.name, side: 'right' } }, line: { width: 0 } } : { color: t.accent, size, opacity: 0.55, line: { width: 0 } },
      })
    }
    const lay: Record<string, any> = { dragmode: 'select', showlegend: enc?.type === 'categorical', legend: { orientation: 'h', y: 1.04, yanchor: 'bottom' }, margin: { l: 60, r: 20, t: 40, b: 60 }, hovermode: 'closest' }
    for (let i = 1; i <= n; i++) {
      lay[`xaxis${i === 1 ? '' : i}`] = { ...axisCommon, title: { text: data.dims[i - 1].name, font: { size: 10.5 } } }
      lay[`yaxis${i === 1 ? '' : i}`] = { ...axisCommon, title: { text: data.dims[i - 1].name, font: { size: 10.5 } } }
    }
    // correlation annotations in the (empty) upper triangle
    const ann: any[] = []
    for (let i = 0; i < n; i++)
      for (let j = i + 1; j < n; j++) {
        const r = data.corr[i][j]
        if (r === null) continue
        ann.push({
          // the diagonal is hidden, so plotly lays out an (n-1)x(n-1) grid; mirror cell of (row j-1, col i)
          xref: 'paper', yref: 'paper', x: (j - 1 + 0.5) / (n - 1), y: 1 - (i + 0.5) / (n - 1), showarrow: false, text: `r = ${r.toFixed(2)}`,
          font: { size: Math.max(9, 15 - n) + Math.abs(r) * 6, color: Math.abs(r) > 0.5 ? (r > 0 ? t.pos : t.neg) : t.text3 },
        })
      }
    if (n === 2 && data.corr[0][1] !== null) {
      ann.length = 0
      ann.push({ xref: 'paper', yref: 'paper', x: 0.98, y: 0.98, xanchor: 'right', yanchor: 'top', showarrow: false, text: `r = ${data.corr[0][1].toFixed(2)}`, font: { size: 13, color: t.text2 } })
    }
    lay.annotations = ann
    return { data: traces, layout: layout(lay) }
  }, [data, theme])

  return (
    <div className="explore-main">
      <div className="card toolbar-card">
        <ColorBySelect value={cfg.color} onChange={(v) => setCfg({ color: v })} />
        <Segmented size="sm" value={String(cfg.n)} onChange={(v) => setCfg({ n: Number(v) })} options={[{ value: '1000', label: '1k pts' }, { value: '2500', label: '2.5k' }, { value: '6000', label: '6k' }]} />
        <span className="muted" style={{ fontSize: 'var(--fs-meta)' }}>Lower triangle: scatter · upper triangle: Pearson r</span>
      </div>
      <Card flush className="plot-card" style={{ flex: 1 }} busy={loading ? 'Building pair plot…' : null}>
        <div className="plot-area" style={{ padding: 6 }}>
          {st.pairVars.length < 2 ? (
            <div className="empty-state">Pick 2–10 variables on the left.</div>
          ) : error ? (
            <div style={{ padding: 16 }}><Notice kind="error" title={error.message}>{error.hint}</Notice></div>
          ) : (
            fig && <Plot data={fig.data} layout={fig.layout} exportName="pairplot" />
          )}
        </div>
        {data?.sampled && <div style={{ padding: '0 16px 12px' }}><Notice>Random sample of {data.rows.length.toLocaleString()} of {data.n.toLocaleString()} rows.</Notice></div>}
      </Card>
    </div>
  )
}
