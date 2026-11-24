import { useMemo } from 'react'
import { ArrowLeftRight, CircleDot } from 'lucide-react'
import { usePageState, useApp } from '../../lib/store'
import { fmt, fmtP } from '../../lib/format'
import { coloredScatter, layout, sequentialScale, tokens } from '../../lib/plot'
import Plot from '../../components/Plot'
import { Card, Field, IconButton, Notice, OptionsPopover, Segmented, Select, Slider, Tile, Toggle } from '../../components/ui'
import { ColorBySelect, numericVars, useAnalysis } from '../common'
import type { ExploreState } from './ExplorePage'

export default function ScatterView({ st, set }: { st: ExploreState; set: (p: Partial<ExploreState>) => void }) {
  const summary = useApp((s) => s.summary)!
  const theme = useApp((s) => s.theme)
  const vars = numericVars(summary)
  const [cfg, setCfg] = usePageState('explore.scatter', { x: null as string | null, y: null as string | null, color: null as string | null, size: null as string | null, bubbleMax: 30, trend: 'ols' as 'none' | 'ols' | 'lowess', mode: 'points' as 'points' | 'density' })
  const x = cfg.x && vars.some((v) => v.name === cfg.x) ? cfg.x : vars[0]?.name
  const y = cfg.y && vars.some((v) => v.name === cfg.y) ? cfg.y : (vars.find((v) => v.config.role === 'target') ?? vars[1] ?? vars[0])?.name
  const opts = vars.map((v) => ({ value: v.name, label: v.name, group: v.config.role === 'target' ? 'Targets' : 'Variables' }))
  const sizeVar = cfg.size && vars.some((v) => v.name === cfg.size) ? cfg.size : null
  const sizeOpts = vars.map((v) => ({ value: v.name, label: v.name, group: v.config.role === 'target' ? 'Targets' : 'Variables' }))
  const body = x && y ? { x, y, color: cfg.color, size: cfg.mode === 'points' ? sizeVar : null, trend: cfg.trend, mode: cfg.mode, transformed: st.transformed } : null
  const { data, loading, error } = useAnalysis<any>('/univariate/scatter', body)

  const fig = useMemo(() => {
    if (!data) return null
    const t = tokens()
    const traces: any[] = []
    if (data.density) {
      traces.push({ type: 'heatmap', x: data.density.x, y: data.density.y, z: data.density.z, colorscale: sequentialScale(), colorbar: { thickness: 10, outlinewidth: 0, title: { text: 'count', side: 'right' } }, hovertemplate: `${x} %{x:.4g}<br>${y} %{y:.4g}<br>count %{z}<extra></extra>`, zsmooth: 'best' })
    } else if (data.points) {
      if (data.size) {
        // bubbles: area ~ value (2nd-98th percentile), largest drawn first so small ones stay visible
        const sz = data.size
        const px = bubblePx(sz.values, sz.p02, sz.p98, cfg.bubbleMax)
        const order = px.map((_: number, i: number) => i).sort((a: number, b: number) => px[b] - px[a])
        const pick = (arr: any[]) => order.map((i: number) => arr[i])
        const enc = data.color ? { ...data.color, values: pick(data.color.values) } : data.color
        const text = pick(data.points.labels.map((l: string, i: number) => `${l}<br>${sz.name}: ${sz.values[i] === null ? 'missing' : fmt(sz.values[i])}`))
        traces.push(...coloredScatter({ x: pick(data.points.x), y: pick(data.points.y), text, enc, sizes: pick(px), xName: x, yName: y }))
      } else {
        traces.push(...coloredScatter({ x: data.points.x, y: data.points.y, text: data.points.labels, enc: data.color, xName: x, yName: y }))
      }
    }
    if (data.trend) traces.push({ type: 'scatter', mode: 'lines', x: data.trend.x, y: data.trend.y, name: cfg.trend === 'ols' ? 'Linear fit' : 'LOWESS', line: { color: t.amber, width: 2.4 }, hoverinfo: 'skip', showlegend: false })
    return { data: traces, layout: layout({ xaxis: { title: { text: x } }, yaxis: { title: { text: y } }, showlegend: !!data.color && data.color.type === 'categorical', legend: { orientation: 'v', x: 1.02, y: 1, xanchor: 'left', itemsizing: 'constant' }, margin: { r: 20 } }) }
  }, [data, theme, cfg.bubbleMax])

  const s = data?.stats
  return (
    <div className="explore-main" style={{ height: '100%' }}>
      <div className="card toolbar-card">
        <div className="grp">
          <span className="lbl">X</span>
          <Select size="sm" value={x} options={opts} onChange={(v) => v && setCfg({ x: v })} width={170} popWidth={240} />
        </div>
        <IconButton icon={<ArrowLeftRight size={13} />} size="sm" title="Swap axes" onClick={() => setCfg({ x: y, y: x })} />
        <div className="grp">
          <span className="lbl">Y</span>
          <Select size="sm" value={y} options={opts} onChange={(v) => v && setCfg({ y: v })} width={170} popWidth={240} />
        </div>
        <div className="vsep" />
        <ColorBySelect value={cfg.color} onChange={(v) => setCfg({ color: v })} />
        <div className="spacer" />
        {/* secondary controls live in one popover; the badge counts the ones changed from the defaults */}
        <OptionsPopover changed={[!!sizeVar, cfg.trend !== 'ols', cfg.mode !== 'points', st.transformed].filter(Boolean).length}>
          <Field label="Show as">
            <Segmented size="sm" value={cfg.mode} onChange={(v) => setCfg({ mode: v })} options={[{ value: 'points', label: 'Points' }, { value: 'density', label: 'Density' }]} />
          </Field>
          <Field label="Bubble size by" hint={cfg.mode === 'density' ? 'Only for points' : undefined}>
            <Select size="sm" value={sizeVar} options={sizeOpts} onChange={(v) => setCfg({ size: v })} placeholder="None" clearable popWidth={260}
              icon={<CircleDot size={13} color="var(--text-3)" />} disabled={cfg.mode === 'density'} />
          </Field>
          <Field label="Fit line">
            <Segmented size="sm" value={cfg.trend} onChange={(v) => setCfg({ trend: v })} options={[{ value: 'none', label: 'None' }, { value: 'ols', label: 'Linear' }, { value: 'lowess', label: 'LOWESS' }]} />
          </Field>
          <Toggle checked={st.transformed} onChange={(v) => set({ transformed: v })} label="Use transformed values" title="Apply the transform set in Dataset setup" />
        </OptionsPopover>
      </div>
      <div className="explore-body">
        <Card flush className="plot-card" busy={loading ? 'Loading…' : null}>
          <div className="plot-area" style={{ padding: 6 }}>
            {error ? <div style={{ padding: 16 }}><Notice kind="error" title={error.message}>{error.hint}</Notice></div> : fig && <Plot data={fig.data} layout={fig.layout} exportName={`scatter_${x}_${y}`} />}
          </div>
          {(data?.sampled || data?.color?.note) && (
            <div style={{ padding: '0 16px 12px' }} className="col">
              {data.sampled && <Notice>Showing a random sample of {data.points.x.length.toLocaleString()} of {data.n.toLocaleString()} points (statistics use all). Use Density mode for the full picture.</Notice>}
              {data.color?.note && <Notice>{data.color.note}</Notice>}
            </div>
          )}
        </Card>
        <div className="stats-side">
          {data?.size && <SizeLegend size={data.size} max={cfg.bubbleMax} onMax={(v) => setCfg({ bubbleMax: v })} />}
          <Card tight>
            <div className="eyebrow">Association</div>
            <div className="tiles" style={{ marginTop: 10 }}>
              <Tile k="Pearson r" v={fmt(s?.pearson_r)} s={s ? `p ${fmtP(s.p)}` : ''} accent />
              <Tile k="Spearman ρ" v={fmt(s?.spearman_rho)} s="rank-based" />
              <Tile k="R²" v={fmt(s?.r2)} s="linear" />
              <Tile k="N" v={data ? data.n.toLocaleString() : '–'} s="complete pairs" />
              {data?.trend?.slope !== undefined && <Tile k="Slope" v={fmt(data.trend.slope)} s={`intercept ${fmt(data.trend.intercept)}`} />}
            </div>
          </Card>
        </div>
      </div>
    </div>
  )
}

const BUBBLE_MIN = 4

/** Marker diameters so that bubble AREA is proportional to the value (robust range: 2nd-98th percentile). */
function bubblePx(values: (number | null)[], lo: number | null, hi: number | null, maxPx: number): number[] {
  const a = lo ?? 0
  const span = (hi ?? a) - a
  return values.map((v) => {
    if (v === null || !Number.isFinite(v)) return 3
    const t = span > 0 ? Math.min(1, Math.max(0, (v - a) / span)) : 0.5
    return Math.sqrt(BUBBLE_MIN * BUBBLE_MIN + t * (maxPx * maxPx - BUBBLE_MIN * BUBBLE_MIN))
  })
}

/** Size legend: three reference bubbles at the 2nd percentile, the median and the 98th percentile. */
function SizeLegend({ size, max, onMax }: { size: any; max: number; onMax: (v: number) => void }) {
  const refs = [size.p02, size.p50, size.p98].filter((v: number | null) => v !== null) as number[]
  const px = bubblePx(refs, size.p02, size.p98, max)
  const h = Math.max(...px, 10) + 4
  let x = 0
  const pos = px.map((d) => {
    const cx = x + d / 2
    x += d + 26
    return cx
  })
  return (
    <Card tight>
      <div className="eyebrow">Bubble size · {size.name}</div>
      <svg width="100%" height={h + 18} viewBox={`0 0 ${Math.max(x, 60)} ${h + 18}`} style={{ marginTop: 10, overflow: 'visible' }}>
        {px.map((d, i) => (
          <g key={i}>
            <circle cx={pos[i]} cy={h - d / 2} r={d / 2} fill="var(--accent)" fillOpacity={0.35} stroke="var(--accent)" strokeWidth={1} />
            <text x={pos[i]} y={h + 14} textAnchor="middle" fontSize={11} fill="var(--text-3)">{fmt(refs[i])}</text>
          </g>
        ))}
      </svg>
      <div className="muted" style={{ fontSize: 'var(--fs-meta)', marginTop: 6 }}>
        Area ∝ value · 2nd, 50th and 98th percentile{size.n_missing ? ` · ${size.n_missing.toLocaleString()} point(s) without a value shown as dots` : ''}
      </div>
      <div style={{ marginTop: 10 }}>
        <Slider label="Largest bubble" value={max} min={12} max={60} step={2} onChange={onMax} format={(v) => `${v} px`} />
      </div>
    </Card>
  )
}
