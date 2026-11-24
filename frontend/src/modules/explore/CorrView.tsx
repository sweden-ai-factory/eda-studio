import { useMemo } from 'react'
import { usePageState, useApp } from '../../lib/store'
import { fmtP } from '../../lib/format'
import { divergingScale, layout, tokens } from '../../lib/plot'
import Plot from '../../components/Plot'
import { Card, MultiSelect, Notice, Segmented, Toggle } from '../../components/ui'
import { numericVars, useAnalysis } from '../common'
import type { ExploreState } from './ExplorePage'

export default function CorrView({ st, set }: { st: ExploreState; set: (p: Partial<ExploreState>) => void }) {
  const summary = useApp((s) => s.summary)!
  const theme = useApp((s) => s.theme)
  const go = useApp((s) => s.go)
  const [cfg, setCfg] = usePageState('explore.corr', { method: 'pearson' as 'pearson' | 'spearman' | 'kendall', cluster: true, columns: [] as string[], labels: true })
  const setScatter = (a: string, b: string) => {
    useApp.getState().setPageState('explore.scatter', { x: a, y: b })
    go('explore:scatter')
  }
  const vars = numericVars(summary)
  const body = { method: cfg.method, cluster: cfg.cluster, columns: cfg.columns.length >= 2 ? cfg.columns : null, transformed: st.transformed }
  const { data, loading, error } = useAnalysis<any>('/univariate/correlation', body)

  const fig = useMemo(() => {
    if (!data) return null
    const t = tokens()
    const n = data.names.length
    const showText = cfg.labels && n <= 22
    const z = data.matrix
    return {
      data: [
        {
          type: 'heatmap', z, x: data.names, y: data.names, zmin: -1, zmax: 1, zmid: 0, colorscale: divergingScale(), xgap: n <= 40 ? 2 : 0, ygap: n <= 40 ? 2 : 0,
          hovertemplate: '%{y} × %{x}<br>r = %{z:.3f}<extra></extra>',
          colorbar: { thickness: 10, outlinewidth: 0, len: 0.9, tickfont: { color: t.text3, size: 10.5 } },
          ...(showText ? { texttemplate: '%{z:.2f}', textfont: { size: n > 14 ? 9 : 10.5 } } : {}),
        },
      ],
      layout: layout({
        margin: { l: 10, r: 10, t: 10, b: 10 },
        xaxis: { tickangle: -40, showgrid: false, tickfont: { size: n > 40 ? 8 : 10.5 }, automargin: true },
        yaxis: { autorange: 'reversed', showgrid: false, tickfont: { size: n > 40 ? 8 : 10.5 }, automargin: true, scaleanchor: 'x' },
        plot_bgcolor: 'rgba(0,0,0,0)',
      }),
    }
  }, [data, cfg.labels, theme])

  return (
    <div className="explore-main" style={{ height: '100%' }}>
      <div className="card toolbar-card">
        <Segmented value={cfg.method} onChange={(v) => setCfg({ method: v })} options={[{ value: 'pearson', label: 'Pearson' }, { value: 'spearman', label: 'Spearman' }, { value: 'kendall', label: 'Kendall' }]} />
        <Toggle checked={cfg.cluster} onChange={(v) => setCfg({ cluster: v })} label="Cluster order" title="Reorder variables by hierarchical clustering of |r|" />
        <Toggle checked={cfg.labels} onChange={(v) => setCfg({ labels: v })} label="Show values" />
        <div className="grp">
          <span className="lbl">Variables</span>
          <MultiSelect size="sm" width={230} values={cfg.columns} options={vars.map((v) => ({ value: v.name, label: v.name, group: v.config.role === 'target' ? 'Targets' : 'Features' }))} onChange={(v) => setCfg({ columns: v })} placeholder="All features & targets" />
        </div>
        <div className="spacer" />
        <Toggle checked={st.transformed} onChange={(v) => set({ transformed: v })} label="Transformed" />
      </div>
      <div className="explore-body" style={{ gridTemplateColumns: 'minmax(0,1fr) 320px' }}>
        <Card flush className="plot-card" busy={loading ? 'Computing correlations…' : null}>
          <div className="plot-area" style={{ padding: 8 }}>
            {error ? (
              <div style={{ padding: 16 }}><Notice kind="error" title={error.message}>{error.hint}</Notice></div>
            ) : (
              fig && <Plot data={fig.data} layout={fig.layout} exportName={`correlation_${cfg.method}`} onClick={(p) => p.x !== p.y && setScatter(String(p.x), String(p.y))} />
            )}
          </div>
          {data?.dropped_constant?.length > 0 && <div style={{ padding: '0 16px 12px' }}><Notice>Constant variables left out: {data.dropped_constant.join(', ')}</Notice></div>}
        </Card>
        <Card tight className="plot-card" title="Strongest pairs" sub={data ? `${data.method} · n = ${data.n_rows.toLocaleString()} · click to open scatter` : ''}>
          <div className="plist pair-list" style={{ overflowY: 'auto', flex: 1, minHeight: 0 }}>
            {data?.top.map((p: any) => (
              <div key={p.a + p.b} className="plist-item" onClick={() => setScatter(p.a, p.b)}>
                <div className="txt">
                  <div className="nm" title={`${p.a} × ${p.b}`}>{p.a} × {p.b}</div>
                  <div className="sub">p {fmtP(p.p)} · n {p.n.toLocaleString()}</div>
                </div>
                <div className="corr-bar">
                  <i style={p.r >= 0 ? { left: '50%', width: `${p.r * 50}%`, background: 'var(--c8)' } : { left: `${50 + p.r * 50}%`, width: `${-p.r * 50}%`, background: 'var(--c1)' }} />
                </div>
                <b className="num" style={{ width: 46, textAlign: 'right', fontSize: 'var(--fs-body)' }}>{p.r.toFixed(2)}</b>
              </div>
            ))}
          </div>
        </Card>
      </div>
    </div>
  )
}
