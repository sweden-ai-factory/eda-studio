import { useMemo } from 'react'
import { Clock3, Rows3, Layers2 } from 'lucide-react'
import { usePageState, useApp } from '../../lib/store'
import { hexToRgba, layout, levelColors, palette, tokens } from '../../lib/plot'
import Plot from '../../components/Plot'
import { Card, Notice, Opt, Segmented, Select, Slider, Toggle } from '../../components/ui'
import { StratifySelect, useAnalysis } from '../common'
import type { ExploreState } from './ExplorePage'

interface TSSettings {
  x: string | null
  by: string | null
  window: number
  stat: 'mean' | 'median' | 'min' | 'max' | 'std'
  raw: boolean
  band: boolean
  mode: 'stacked' | 'overlay'
}

export default function TimeSeriesView({ st, set }: { st: ExploreState; set: (p: Partial<ExploreState>) => void }) {
  const summary = useApp((s) => s.summary)!
  const theme = useApp((s) => s.theme)
  const timeCols = summary.columns.filter((c) => c.config.kind === 'datetime' && c.config.role !== 'excluded')
  const defaultX = timeCols.find((c) => c.config.role === 'time')?.name ?? timeCols[0]?.name ?? '__row__'
  const [cfg, setCfg] = usePageState<TSSettings>('explore.ts', { x: null, by: null, window: 1, stat: 'mean', raw: true, band: false, mode: 'stacked' })
  const x = cfg.x ?? defaultX
  const xOpts: Opt[] = [
    { value: '__row__', label: 'Row order', group: 'General' },
    ...timeCols.map((c) => ({ value: c.name, label: c.name, group: 'Date / time' })),
    ...summary.columns.filter((c) => c.config.kind === 'numeric' && c.config.role !== 'excluded').map((c) => ({ value: c.name, label: c.name, group: 'Numeric' })),
  ]
  const body = st.tsVars.length
    ? { columns: st.tsVars, x: x === '__row__' ? null : x, by: cfg.by, window: cfg.window, stat: cfg.stat, band: cfg.band && cfg.window > 1, show_raw: cfg.raw, normalize: cfg.mode === 'overlay', transformed: st.transformed }
    : null
  const { data, loading, error } = useAnalysis<any>('/univariate/timeseries', body, { debounce: 200 })

  const fig = useMemo(() => (data ? buildFig(data, cfg, x) : null), [data, cfg.mode, theme])
  const xLabel = x === '__row__' ? 'Row' : x
  return (
    <div className="explore-main">
      <div className="card toolbar-card">
        <div className="grp">
          <span className="lbl">X axis</span>
          <Select size="sm" value={x} options={xOpts} onChange={(v) => setCfg({ x: v })} width={170} popWidth={240} icon={<Clock3 size={13} color="var(--text-3)" />} />
        </div>
        <div className="grp">
          <span className="lbl">Split by</span>
          <StratifySelect value={cfg.by} onChange={(v) => setCfg({ by: v })} width={170} />
        </div>
        <Segmented size="sm" value={cfg.mode} onChange={(v) => setCfg({ mode: v })} options={[{ value: 'stacked', label: 'Panels', icon: <Rows3 size={12} /> }, { value: 'overlay', label: 'Overlay (z-score)', icon: <Layers2 size={12} /> }]} />
        <div className="vsep" />
        <div style={{ width: 170 }}>
          <Slider label="Rolling window" value={cfg.window} min={1} max={301} step={1} format={(v) => (v <= 1 ? 'off' : `${v} pts`)} onChange={(v) => setCfg({ window: v })} />
        </div>
        {cfg.window > 1 && (
          <>
            <Segmented size="sm" value={cfg.stat} onChange={(v) => setCfg({ stat: v })} options={['mean', 'median', 'min', 'max', 'std'].map((s) => ({ value: s as any, label: s }))} />
            <Toggle checked={cfg.raw} onChange={(v) => setCfg({ raw: v })} label="Raw" />
            {cfg.stat === 'mean' && <Toggle checked={cfg.band} onChange={(v) => setCfg({ band: v })} label="±1σ band" />}
          </>
        )}
      </div>
      <Card flush className="plot-card" style={{ flex: 1 }} busy={loading ? 'Computing series…' : null}>
        <div className="plot-area" style={{ padding: 6 }}>
          {!st.tsVars.length ? (
            <div className="empty-state">Pick one or more variables on the left.</div>
          ) : error ? (
            <div style={{ padding: 16 }}><Notice kind="error" title={error.message}>{error.hint}</Notice></div>
          ) : (
            fig && <Plot data={fig.data} layout={fig.layout} exportName={`timeseries_${xLabel}`} />
          )}
        </div>
        {data?.many_groups && (
          <div style={{ padding: '0 16px 12px' }}>
            <Notice>{data.groups.length} groups - lines are drawn in one colour; hover a line to identify its group.</Notice>
          </div>
        )}
      </Card>
    </div>
  )
}

function buildFig(d: any, cfg: TSSettings, x: string) {
  const t = tokens()
  const vars: string[] = d.columns
  const groups: string[] = d.groups
  const byGroup = groups.length > 1
  const many = d.many_groups
  const gColors = levelColors(groups.slice(0, 8), d.colors)
  const vColors = palette()
  const stacked = cfg.mode === 'stacked' && vars.length > 1
  const data: any[] = []
  const shownLegend = new Set<string>()
  const n = vars.length
  const gap = 0.035
  const h = stacked ? (1 - gap * (n - 1)) / n : 1

  d.series.forEach((s: any) => {
    const vi = vars.indexOf(s.var)
    const axis = stacked ? (vi === 0 ? 'y' : `y${vi + 1}`) : 'y'
    let color: string
    if (many) color = t.muted
    else if (byGroup) color = gColors[s.group] ?? t.muted
    else if (n > 1) color = vColors[vi % vColors.length] // one colour per series / panel
    else color = t.accent
    const name = byGroup ? s.group : s.var
    const legendKey = byGroup ? s.group : s.var
    const showlegend = !many && (byGroup || (!stacked && n > 1)) && !shownLegend.has(legendKey)
    shownLegend.add(legendKey)
    const hover = `${byGroup ? `${s.group} · ` : ''}${s.var}<br>%{x}<br>%{y:.4g}<extra></extra>`
    if (s.band) {
      data.push({ type: 'scatter', mode: 'lines', x: s.band.x, y: s.band.lo, line: { width: 0 }, yaxis: axis, showlegend: false, hoverinfo: 'skip', legendgroup: legendKey })
      data.push({ type: 'scatter', mode: 'lines', x: s.band.x, y: s.band.hi, line: { width: 0 }, fill: 'tonexty', fillcolor: hexToRgba(color, 0.14), yaxis: axis, showlegend: false, hoverinfo: 'skip', legendgroup: legendKey })
    }
    if (s.raw) {
      const dim = !!s.smooth
      data.push({
        type: 'scattergl', mode: 'lines', x: s.raw.x, y: s.raw.y, name, legendgroup: legendKey, yaxis: axis,
        line: { color: dim ? hexToRgba(color, 0.35) : many ? hexToRgba(color, 0.55) : color, width: dim ? 1 : 1.4 },
        showlegend: showlegend && !s.smooth, hovertemplate: hover,
      })
    }
    if (s.smooth) {
      data.push({
        type: 'scattergl', mode: 'lines', x: s.smooth.x, y: s.smooth.y, name, legendgroup: legendKey, yaxis: axis,
        line: { color: many ? hexToRgba(color, 0.7) : color, width: 2.2 }, showlegend, hovertemplate: `${cfg.stat} · ` + hover,
      })
    }
  })

  const lay: Record<string, any> = {
    showlegend: !many && (byGroup || (!stacked && n > 1)),
    legend: { orientation: 'h', y: 1.02, yanchor: 'bottom', x: 0 },
    margin: { t: 34, l: 64 },
    hovermode: many ? 'closest' : 'x unified',
    xaxis: { title: { text: x === '__row__' ? 'Row' : x }, anchor: stacked ? `y${n > 1 ? n : ''}` : 'y', showspikes: true, spikemode: 'across', spikethickness: 1, spikecolor: t.axis, spikedash: 'dot' },
  }
  if (d.x_is_time) lay.xaxis.type = 'date'
  if (stacked) {
    vars.forEach((v, i) => {
      const key = i === 0 ? 'yaxis' : `yaxis${i + 1}`
      const top = 1 - i * (h + gap)
      lay[key] = { domain: [top - h, top], title: { text: v, font: { size: 11 } }, zeroline: false }
    })
  } else {
    lay.yaxis = { title: { text: d.normalized ? 'z-score' : vars[0] } }
  }
  return { data, layout: layout(lay) }
}
