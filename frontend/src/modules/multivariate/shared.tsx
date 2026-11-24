import { ReactNode, useEffect, useMemo, useRef, useState } from 'react'
import { Ban, Box, Crosshair, Hand, Lasso, Pencil, SquareDashed, Trash2, ZoomIn } from 'lucide-react'
import { api } from '../../lib/api'
import { notify, notifyError, usePageState, useApp } from '../../lib/store'
import { excludeRows } from '../../lib/actions'
import type { ColorEncoding, SelectionInfo, Summary } from '../../lib/types'
import { fmt, fmtP } from '../../lib/format'
import { coloredScatter, layout, tokens } from '../../lib/plot'
import Plot, { SelectionEvent } from '../../components/Plot'
import { Button, Card, EmptyState, IconButton, Notice, Segmented, Select, Toggle } from '../../components/ui'
import { ColorBySelect } from '../common'
import './mv.css'

/* ------------------------------------------------------------------ color encodings */
const colorCache = new Map<string, ColorEncoding | null>()

export function useColorEncoding(model: string, column: string | null, modelStamp: string | number | null) {
  const dataVersion = useApp((s) => s.summary?.data_version)
  const [enc, setEnc] = useState<ColorEncoding | null>(null)
  const [loading, setLoading] = useState(false)
  useEffect(() => {
    if (!column || modelStamp === null) {
      setEnc(null)
      return
    }
    const key = `${model}|${column}|${modelStamp}|${dataVersion}`
    if (colorCache.has(key)) {
      setEnc(colorCache.get(key)!)
      return
    }
    let alive = true
    setLoading(true)
    api
      .post<{ color: ColorEncoding }>('/embed/color', { model, column })
      .then((r) => {
        colorCache.set(key, r.color)
        if (alive) setEnc(r.color)
      })
      .catch((e) => {
        if (alive) {
          setEnc(null)
          if (e?.status !== 409) notifyError(e)
        }
      })
      .finally(() => alive && setLoading(false))
    return () => {
      alive = false
    }
  }, [model, column, modelStamp, dataVersion])
  return { enc, loading }
}

/* ------------------------------------------------------------------ point labels */
export const LABEL_ALL_MAX = 150
export const LABEL_TOP_N = 15

/** Which points to label: all of them for small sets, else the most extreme in the current view. */
export function labelIndices(x: (number | null)[], y: (number | null)[], topN = LABEL_TOP_N): number[] {
  const n = x.length
  const ok = (i: number) => x[i] !== null && y[i] !== null && Number.isFinite(x[i]) && Number.isFinite(y[i])
  if (n <= LABEL_ALL_MAX) return Array.from({ length: n }, (_, i) => i).filter(ok)
  const sd = (v: (number | null)[]) => {
    let m = 0, q = 0, c = 0
    for (const a of v) if (a !== null && Number.isFinite(a)) { c++; const d = a - m; m += d / c; q += d * (a - m) }
    return { m, s: Math.sqrt(q / Math.max(1, c - 1)) || 1 }
  }
  const sx = sd(x), sy = sd(y)
  const dist: [number, number][] = []
  for (let i = 0; i < n; i++) if (ok(i)) dist.push([(((x[i] as number) - sx.m) / sx.s) ** 2 + (((y[i] as number) - sy.m) / sy.s) ** 2, i])
  dist.sort((p, q) => q[0] - p[0])
  // declutter: skip a point whose label would sit on top of an already chosen (more extreme) one
  const xs = dist.map((d) => x[d[1]] as number), ys = dist.map((d) => y[d[1]] as number)
  const rx = (Math.max(...xs) - Math.min(...xs)) || 1, ry = (Math.max(...ys) - Math.min(...ys)) || 1
  const chosen: number[] = []
  for (const [, i] of dist) {
    const xi = x[i] as number, yi = y[i] as number
    if (chosen.every((j) => (((x[j] as number) - xi) / rx / 0.3) ** 2 + (((y[j] as number) - yi) / ry / 0.09) ** 2 > 1)) chosen.push(i)
    if (chosen.length >= topN) break
  }
  return chosen
}

/** Outward label placement for variable plots (loadings, weights): labels point away from the origin,
 *  and close neighbours alternate above/below so they do not overprint. */
export function outwardPositions(x: number[], y: number[]): string[] {
  const rx = (Math.max(...x.map(Math.abs)) || 1) * 2, ry = (Math.max(...y.map(Math.abs)) || 1) * 2
  const order = x.map((_, i) => i).sort((a, b) => y[b] - y[a])
  const pos: string[] = new Array(x.length)
  const placed: number[] = []
  for (const i of order) {
    const side = x[i] >= 0 ? 'right' : 'left'
    const crowded = placed.filter((j) => Math.abs(x[j] - x[i]) / rx < 0.12 && Math.abs(y[j] - y[i]) / ry < 0.05).length
    pos[i] = `${['middle', 'top', 'bottom'][crowded % 3]} ${side}`
    placed.push(i)
  }
  return pos
}

/** Axis range with room for text labels around the points. */
export function paddedRange(v: number[], pad = 0.22): [number, number] {
  const lo = Math.min(0, ...v), hi = Math.max(0, ...v)
  const span = hi - lo || 1
  return [lo - span * pad, hi + span * pad]
}

export const shortLabel = (s: string | undefined, max = 26) => (!s ? '' : s.length > max ? s.slice(0, max - 1) + '…' : s)

/* ------------------------------------------------------------------ score map */
export type Tool = 'lasso' | 'select' | 'zoom' | 'pan'

export interface ScoreMapProps {
  model: 'pca' | 'pls' | 'tsne'
  stamp: string | number | null
  coords: number[][]
  axes: string[]
  labels: string[]
  axisLabels?: string[]
  colorBy: string | null
  onColorBy: (v: string | null) => void
  comps: [number, number]
  onComps?: (c: [number, number]) => void
  ellipse?: { eig: number[]; t2: number } | null
  extraTraces?: any[]
  title?: ReactNode
  sub?: ReactNode
  actions?: ReactNode
  /** rightmost header control (e.g. expand / collapse) */
  corner?: ReactNode
  allow3d?: boolean
  presetEncoding?: ColorEncoding | null
  exportName?: string
  hoverExtra?: (i: number) => string
}

export function ScoreMap(p: ScoreMapProps) {
  const theme = useApp((s) => s.theme)
  const [tool, setTool] = useState<Tool>('lasso')
  const [three, setThree] = useState(false)
  const [showEllipse, setShowEllipse] = useState(true)
  const [lab, setLab] = usePageState(`labels.${p.model}`, { show: true })
  const { enc: fetched, loading } = useColorEncoding(p.model, p.presetEncoding ? null : p.colorBy, p.stamp)
  const enc = p.presetEncoding ?? fetched
  const [a, b] = p.comps
  const can3d = p.allow3d && p.axes.length >= 3
  const is3d = can3d && three
  const c = Math.min(p.axes.length - 1, Math.max(a, b) + 1 === p.axes.length ? 0 : Math.max(a, b) + 1)

  const fig = useMemo(() => {
    if (!p.coords.length) return null
    const t = tokens()
    const x = p.coords.map((r) => r[a])
    const y = p.coords.map((r) => r[b])
    const z = is3d ? p.coords.map((r) => r[c]) : undefined
    const traces = coloredScatter({ x, y, z, text: p.labels, enc, xName: p.axisLabels?.[a] ?? p.axes[a], yName: p.axisLabels?.[b] ?? p.axes[b] })
    const shapes: any[] = []
    if (!is3d && showEllipse && p.ellipse && p.ellipse.eig[a] && p.ellipse.eig[b]) {
      const th = Array.from({ length: 121 }, (_, i) => (i / 120) * 2 * Math.PI)
      const ra = Math.sqrt(p.ellipse.t2 * p.ellipse.eig[a])
      const rb = Math.sqrt(p.ellipse.t2 * p.ellipse.eig[b])
      traces.unshift({ type: 'scatter', mode: 'lines', x: th.map((v) => ra * Math.cos(v)), y: th.map((v) => rb * Math.sin(v)), line: { color: t.text3, width: 1.2, dash: 'dash' }, hoverinfo: 'skip', showlegend: false, name: 'T² 95%' })
    }
    if (p.extraTraces && !is3d) traces.push(...p.extraTraces)
    if (lab.show && !is3d) {
      const idx = labelIndices(x, y)
      if (idx.length)
        traces.push({
          type: 'scatter', mode: 'text', x: idx.map((i) => x[i]), y: idx.map((i) => y[i]), text: idx.map((i) => shortLabel(p.labels[i])),
          textposition: 'top center', textfont: { size: 10.5, color: t.text2 }, hoverinfo: 'skip', showlegend: false, cliponaxis: false, name: 'labels',
        })
    }
    const catLegend = enc?.type === 'categorical'
    const lay: Record<string, any> = is3d
      ? {
          scene: {
            xaxis: { title: { text: p.axisLabels?.[a] ?? p.axes[a] }, gridcolor: t.grid, zerolinecolor: t.axis, color: t.text3, backgroundcolor: 'rgba(0,0,0,0)' },
            yaxis: { title: { text: p.axisLabels?.[b] ?? p.axes[b] }, gridcolor: t.grid, zerolinecolor: t.axis, color: t.text3 },
            zaxis: { title: { text: p.axisLabels?.[c] ?? p.axes[c] }, gridcolor: t.grid, zerolinecolor: t.axis, color: t.text3 },
            bgcolor: 'rgba(0,0,0,0)',
          },
          margin: { l: 0, r: 0, t: 0, b: 0 },
        }
      : {
          dragmode: tool,
          xaxis: { title: { text: p.axisLabels?.[a] ?? p.axes[a] }, zeroline: true, zerolinecolor: t.axis },
          yaxis: { title: { text: p.axisLabels?.[b] ?? p.axes[b] }, zeroline: true, zerolinecolor: t.axis },
          shapes,
        }
    lay.showlegend = catLegend
    lay.legend = { orientation: 'v', x: 1.01, y: 0.93, yanchor: 'top', xanchor: 'left', font: { size: 11 } }
    lay.margin = { ...(lay.margin || {}), r: catLegend ? 10 : 20 }
    lay.uirevision = `${p.model}-${a}-${b}-${is3d}`
    return { data: traces, layout: layout(lay) }
  }, [p.coords, p.labels, enc, a, b, c, is3d, showEllipse, p.ellipse?.eig, p.ellipse?.t2, p.extraTraces, tool, theme, lab.show])

  const [rev, setRev] = useState(0)
  const onSelected = async (e: SelectionEvent) => {
    if (!e.lasso && !e.range) return
    try {
      const res = await api.post<{ selection: SelectionInfo; summary: Summary }>('/embed/select', {
        model: p.model, axes: [a, b], polygon: e.lasso ?? null, range: e.range ?? null,
      })
      useApp.getState().setSummary(res.summary)
      useApp.getState().setPageState('mv.groups', { active: res.selection.id })
      notify(`${res.selection.name} created`, `${res.selection.n.toLocaleString()} observations - see the Groups panel for contributions.`)
      setRev((r) => r + 1)
    } catch (err) {
      notifyError(err)
    }
  }

  const compOpts = p.axes.map((ax, i) => ({ value: String(i), label: p.axisLabels?.[i] ?? ax }))
  return (
    <Card
      flush
      className="plot-card"
      style={{ flex: 1, minWidth: 0 }}
      title={p.title}
      sub={p.sub}
      actions={
        <>
          {p.actions}
          <ColorBySelect value={p.colorBy} onChange={p.onColorBy} width={180} />
          {p.corner}
        </>
      }
      busy={loading ? 'Coloring…' : null}
    >
      <div className="map-toolbar">
        {p.onComps && p.axes.length > 2 && (
          <>
            <Select size="sm" width={130} value={String(a)} options={compOpts} onChange={(v) => v && p.onComps!([Number(v), b])} />
            <span className="dim">vs</span>
            <Select size="sm" width={130} value={String(b)} options={compOpts} onChange={(v) => v && p.onComps!([a, Number(v)])} />
          </>
        )}
        {!is3d && (
          <Segmented
            size="sm"
            value={tool}
            onChange={setTool}
            options={[
              { value: 'lasso', icon: <Lasso size={13} />, title: 'Lasso: draw around points to create a group' },
              { value: 'select', icon: <SquareDashed size={13} />, title: 'Box select: create a group' },
              { value: 'zoom', icon: <ZoomIn size={13} />, title: 'Zoom (double-click to reset)' },
              { value: 'pan', icon: <Hand size={13} />, title: 'Pan' },
            ]}
          />
        )}
        {!is3d && <Toggle checked={lab.show} onChange={(v) => setLab({ show: v })} label="Labels" title={p.coords.length > LABEL_ALL_MAX ? `Labels the ${LABEL_TOP_N} most extreme observations` : 'Label every observation'} />}
        {p.ellipse && !is3d && <Toggle checked={showEllipse} onChange={setShowEllipse} label="T² 95%" />}
        {can3d && <Toggle checked={three} onChange={setThree} label="3D" />}
        <div className="spacer" />
        {!is3d && (tool === 'lasso' || tool === 'select') && <span className="dim" style={{ fontSize: 'var(--fs-meta)' }}>{tool === 'lasso' ? 'Draw a lasso' : 'Drag a box'} to create a group</span>}
      </div>
      <div className="plot-area" style={{ padding: '0 6px 6px' }}>
        {fig && <Plot data={fig.data} layout={fig.layout} onSelected={onSelected} revision={`${rev}-${theme}`} exportName={p.exportName ?? `${p.model}_scores`} />}
      </div>
      {enc?.note && <div style={{ padding: '0 14px 10px' }}><Notice>{enc.note}</Notice></div>}
    </Card>
  )
}

/* ------------------------------------------------------------------ groups panel */
export function GroupsPanel({ onContrib }: { onContrib?: (id: string) => void }) {
  const summary = useApp((s) => s.summary)!
  const active = useApp((s) => s.pageState['mv.groups']?.active as string | undefined)
  const setActive = (id: string) => useApp.getState().setPageState('mv.groups', { active: id })
  const [editing, setEditing] = useState<string | null>(null)
  const [name, setName] = useState('')
  const sels = summary.selections
  const rename = async (id: string) => {
    setEditing(null)
    try {
      useApp.getState().setSummary(await api.put<Summary>(`/dataset/selections/${id}`, { name }))
    } catch (e) {
      notifyError(e)
    }
  }
  const remove = async (id: string) => {
    try {
      useApp.getState().setSummary(await api.del<Summary>(`/dataset/selections/${id}`))
    } catch (e) {
      notifyError(e)
    }
  }
  return (
    <Card tight className="groups-card" title="Groups" sub={sels.length ? 'Usable everywhere as “Lasso groups”' : undefined}>
      {sels.length === 0 ? (
        <div className="muted" style={{ fontSize: 'var(--fs-meta)' }}>
          <Lasso size={13} style={{ verticalAlign: -2 }} /> Draw a lasso around observations in a score plot to create a group, then compare it with the rest.
        </div>
      ) : (
        <div className="plist">
          {sels.map((s) => (
            <div key={s.id} className={'plist-item' + (active === s.id ? ' on' : '')} onClick={() => setActive(s.id)}>
              <span className="gdot" style={{ background: s.color, boxShadow: `0 0 8px ${s.color}` }} />
              <div className="txt">
                {editing === s.id ? (
                  <input
                    autoFocus
                    className="input sm"
                    value={name}
                    onChange={(e) => setName(e.target.value)}
                    onBlur={() => rename(s.id)}
                    onKeyDown={(e) => {
                      if (e.key === 'Enter') rename(s.id)
                      if (e.key === 'Escape') setEditing(null)
                    }}
                    onClick={(e) => e.stopPropagation()}
                  />
                ) : (
                  <div className="nm" onDoubleClick={() => { setEditing(s.id); setName(s.name) }}>{s.name}</div>
                )}
                <div className="sub">
                  {s.n.toLocaleString()} obs · from {s.source.toUpperCase()}
                </div>
              </div>
              <IconButton icon={<Pencil size={12} />} size="xs" title="Rename" onClick={(e) => { e.stopPropagation(); setEditing(s.id); setName(s.name) }} />
              <IconButton icon={<Ban size={12} />} size="xs" title="Exclude these observations from all analyses" onClick={(e) => { e.stopPropagation(); excludeRows({ selection: s.id }) }} />
              <IconButton icon={<Trash2 size={12} />} size="xs" title="Delete group" onClick={(e) => { e.stopPropagation(); remove(s.id) }} />
              {onContrib && (
                <div className="pbtn" title="Show contributions" onClick={(e) => { e.stopPropagation(); setActive(s.id); onContrib(s.id) }}>
                  <Crosshair size={13} />
                </div>
              )}
            </div>
          ))}
        </div>
      )}
    </Card>
  )
}

/* ------------------------------------------------------------------ contributions */
export function ContributionView({ comps, axisNames }: { comps: [number, number]; axisNames: string[] }) {
  const summary = useApp((s) => s.summary)!
  const theme = useApp((s) => s.theme)
  const active = useApp((s) => s.pageState['mv.groups']?.active as string | undefined)
  const sels = summary.selections
  const group = sels.find((s) => s.id === active) ?? sels[sels.length - 1]
  const [ref, setRef] = useState('rest')
  const [method, setMethod] = useState<'weighted' | 'difference' | 'effect'>('weighted')
  const [sorted, setSorted] = useState(true)
  const [top, setTop] = useState(true)
  const [data, setData] = useState<any>(null)
  const [loading, setLoading] = useState(false)
  const [err, setErr] = useState<any>(null)
  const reqId = useRef(0)

  useEffect(() => {
    if (!group) return
    const id = ++reqId.current
    setLoading(true)
    api
      .post<any>('/embed/contribution', { group: group.id, reference: ref, method, comps })
      .then((d) => id === reqId.current && (setData(d), setErr(null)))
      .catch((e) => id === reqId.current && (setErr(e), setData(null)))
      .finally(() => id === reqId.current && setLoading(false))
  }, [group?.id, group?.n, ref, method, comps[0], comps[1], summary.version])

  const fig = useMemo(() => {
    if (!data) return null
    const t = tokens()
    let idx = data.names.map((_: any, i: number) => i)
    if (sorted) idx.sort((i: number, j: number) => Math.abs(data.values[j] ?? 0) - Math.abs(data.values[i] ?? 0))
    if (top && idx.length > 30) idx = idx.slice(0, 30)
    const roleColor = (r: string) => (r === 'target' ? t.accent : r === 'onehot' ? t.green : t.blue)
    const names = idx.map((i: number) => data.names[i])
    const vals = idx.map((i: number) => data.values[i])
    const ps = idx.map((i: number) => data.p[i])
    return {
      data: [
        {
          type: 'bar', x: names, y: vals,
          marker: { color: idx.map((i: number) => roleColor(data.roles[i])), opacity: idx.map((i: number) => (method === 'effect' && data.p[i] !== null && data.p[i] > 0.05 ? 0.4 : 0.95)), line: { width: 0 } },
          customdata: ps.map((p: any) => (p === null || p === undefined ? '' : `<br>p = ${fmtP(p)}`)),
          hovertemplate: '<b>%{x}</b><br>%{y:.4g}%{customdata}<extra></extra>',
        },
      ],
      layout: layout({
        margin: { b: 110, t: 14 }, bargap: 0.28,
        xaxis: { type: 'category', tickangle: -45 },
        yaxis: { title: { text: data.unit }, zeroline: true, zerolinecolor: t.axis },
      }),
    }
  }, [data, sorted, top, theme, method])

  if (!sels.length)
    return (
      <Card className="plot-card" style={{ flex: 1 }}>
        <EmptyState icon={<Lasso size={26} />} title="No groups yet">
          Use the lasso or box tool in the score plot to select observations. EDA Studio then shows which variables make that group different.
        </EmptyState>
      </Card>
    )
  const refOpts = [{ value: 'rest', label: 'All other observations' }, { value: 'all', label: 'All observations (average)' }, ...sels.filter((s) => s.id !== group?.id).map((s) => ({ value: s.id, label: s.name, group: 'Groups' }))]
  return (
    <Card
      flush
      className="plot-card"
      style={{ flex: 1 }}
      title={
        <span className="row" style={{ gap: 8 }}>
          <span className="gdot" style={{ background: group?.color }} /> {group?.name} vs {refOpts.find((o) => o.value === ref)?.label.toLowerCase()}
        </span>
      }
      sub={data ? `${data.n_group.toLocaleString()} vs ${data.n_ref.toLocaleString()} observations${method === 'weighted' ? ` · weighted by ${axisNames[comps[0]]}/${axisNames[comps[1]]}` : ''}` : ''}
      busy={loading ? 'Computing contributions…' : null}
      actions={
        <>
          <Select size="sm" width={150} value={group?.id} options={sels.map((s) => ({ value: s.id, label: s.name }))} onChange={(v) => v && useApp.getState().setPageState('mv.groups', { active: v })} />
          <Select size="sm" width={190} value={ref} options={refOpts} onChange={(v) => v && setRef(v)} />
        </>
      }
    >
      <div className="map-toolbar">
        <Segmented
          size="sm"
          value={method}
          onChange={setMethod}
          options={[
            { value: 'weighted', label: 'Score contribution', title: 'Scaled difference × loadings of the shown components (sums to the T² distance between the group means)' },
            { value: 'difference', label: 'Scaled difference', title: 'Difference of group means in scaled units' },
            { value: 'effect', label: "Effect size (d)", title: "Cohen's d with Welch t-test p-values (faded bars: p > 0.05)" },
          ]}
        />
        <Toggle checked={sorted} onChange={setSorted} label="Sort by size" />
        <Toggle checked={top} onChange={setTop} label="Top 30" />
        <div className="spacer" />
        <span className="legend-dot" style={{ background: 'var(--c5)' }} /> <span className="dim" style={{ fontSize: 'var(--fs-meta)' }}>feature</span>
        <span className="legend-dot" style={{ background: 'var(--c4)' }} /> <span className="dim" style={{ fontSize: 'var(--fs-meta)' }}>one-hot</span>
        <span className="legend-dot" style={{ background: 'var(--accent)' }} /> <span className="dim" style={{ fontSize: 'var(--fs-meta)' }}>target</span>
      </div>
      <div className="plot-area" style={{ padding: '0 6px 6px' }}>
        {err ? <div style={{ padding: 16 }}><Notice kind="error" title={err.message}>{err.hint}</Notice></div> : fig && <Plot data={fig.data} layout={fig.layout} exportName={`contribution_${group?.name}`} />}
      </div>
    </Card>
  )
}

/* ------------------------------------------------------------------ misc */
export function Kpi({ label, value, sub, accent }: { label: string; value: ReactNode; sub?: ReactNode; accent?: boolean }) {
  return (
    <div className={'kpi' + (accent ? ' accent' : '')}>
      <div className="k">{label}</div>
      <div className="v">{value}</div>
      {sub && <div className="s">{sub}</div>}
    </div>
  )
}

export const r2fmt = (v: number | null | undefined) => (v === null || v === undefined ? '–' : v.toFixed(3))
export { fmt }
export const ICONS = { Box }
