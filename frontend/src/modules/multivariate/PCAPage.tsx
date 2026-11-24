import { useEffect, useMemo, useState } from 'react'
import { Activity, BarChart3, Crosshair, GitBranch, Layers, ScatterChart, ShieldAlert } from 'lucide-react'
import { api } from '../../lib/api'
import { runBusy, usePageState, useApp, useResult } from '../../lib/store'
import { excludeRows } from '../../lib/actions'
import { fmt, pct } from '../../lib/format'
import { coloredScatter, hexToRgba, layout, palette, tokens } from '../../lib/plot'
import Plot from '../../components/Plot'
import { ExpandButton, PanePair, type PaneMode } from '../../components/PanePair'
import { Button, Card, EmptyState, Field, Modal, Notes, Notice, PageTabs, RunButton, Segmented, Select, SettingsFold, Slider, StaleBar, Toggle } from '../../components/ui'
import { ContributionView, GroupsPanel, Kpi, LABEL_ALL_MAX, outwardPositions, paddedRange, ScoreMap, shortLabel, useColorEncoding } from './shared'

interface PCASettings {
  auto: boolean
  nComp: number
  cv: boolean
  colorBy: string | null
  comps: [number, number]
  tab: 'map' | 'biplot' | 'variance' | 'diag' | 'vars' | 'contrib'
  mapView: PaneMode
  loadType: 'p' | 'corr'
  labels: boolean
  varComp: number
}

const roleColor = (): Record<string, string> => {
  const p = palette()
  return { feature: p[0], onehot: p[3], target: p[1] } // teal, purple, green dark
}

export default function PCAPage() {
  const summary = useApp((s) => s.summary)!
  const busy = useApp((s) => s.busy.pca)
  const theme = useApp((s) => s.theme)
  const firstGroup = summary.columns.find((c) => c.config.role === 'group')?.name ?? null
  const [st, set] = usePageState<PCASettings>('pca', { auto: true, nComp: 5, cv: true, colorBy: firstGroup, comps: [0, 1], tab: 'map', loadType: 'p', labels: true, varComp: 0, mapView: 'both' })
  const { data, stale } = useResult<any>('pca')
  const [editing, setEditing] = useState(false)

  const run = () =>
    runBusy('pca', 'Fitting PCA…', async () => {
      const d = await api.post<any>('/pca/run', { n_comp: st.auto ? null : st.nComp, cv: st.cv })
      useApp.getState().setResult('pca', d)
      const A = d.summary.n_comp
      if (st.comps[0] >= A || st.comps[1] >= A) set({ comps: [0, Math.min(1, A - 1)] })
      setEditing(false)
    })

  useEffect(() => {
    if (!data && summary.matrix.ok && !busy) run()
  }, [])

  const setTargetsIncluded = async (v: boolean) => {
    try {
      const cols = Object.fromEntries(summary.columns.map((c) => [c.name, c.config]))
      useApp.getState().setSummary(await api.put<any>('/dataset/config', { config: { ...summary.config, include_targets: v, columns: cols } }))
    } catch (e) {
      /* handled globally */
    }
  }

  const nTargets = summary.columns.filter((c) => c.config.role === 'target').length
  const s = data?.summary
  const axes: string[] = useMemo(() => (s ? Array.from({ length: s.n_comp }, (_, i) => `PC${i + 1}`) : []), [s])
  const axisLabels = useMemo(() => (s ? axes.map((a, i) => `${a} (${pct(s.r2x[i], 1)})`) : []), [s, axes])
  const comps: [number, number] = s ? [Math.min(st.comps[0], s.n_comp - 1), Math.min(st.comps[1], s.n_comp - 1)] : [0, 1]

  const colorFromVariable = (name: string, source: string) => {
    const col = summary.columns.find((c) => c.name === name) ? name : source
    set({ colorBy: col })
  }

  return (
    <div className="mv">
      <div className="mv-side">
        <Card tight>
          <RunButton label={data ? 'Refit PCA' : 'Fit PCA'} sub={`${summary.matrix.n_rows?.toLocaleString() ?? '–'} obs · ${(summary.matrix.n_features ?? 0) + (summary.matrix.n_onehot ?? 0)} variables`} busy={!!busy} onClick={run} stale={stale} disabled={!summary.matrix.ok} />
          <div style={{ marginTop: 14 }}>
          <SettingsFold
            folded={!!data && !editing}
            onUnfold={() => setEditing(true)}
            summary={[st.auto ? 'Up to 10 components' : `${st.nComp} components`, st.cv ? 'cross-validated' : 'no CV', nTargets > 0 ? (summary.config.include_targets ? 'targets in the fit' : 'targets passive') : null]}
          >
          <div className="side-sec">
            <Toggle checked={st.auto} onChange={(v) => set({ auto: v })} label="Up to 10 components" />
            {!st.auto && <Slider label="Components" value={st.nComp} min={1} max={20} onChange={(v) => set({ nComp: v })} />}
            <Toggle checked={st.cv} onChange={(v) => set({ cv: v })} label="Cross-validate (Q²)" />
            {nTargets > 0 && <Toggle checked={summary.config.include_targets} onChange={setTargetsIncluded} label="Targets shape the model" title="Off: targets are passive (projected) - recommended" />}
          </div>
          </SettingsFold>
          </div>
        </Card>
        {!summary.matrix.ok && <Notice kind="warn" title={summary.matrix.error}>{summary.matrix.hint}</Notice>}
        {s && (
          <Card tight title="Model">
            <div className="kpis">
              <Kpi label="R²X (cum)" value={pct(s.r2x_cum[s.n_comp - 1], 1)} sub={`${s.n_comp} components`} accent />
              <Kpi label="Q² (cum)" value={s.q2_cum ? s.q2_cum[Math.min(s.suggested, s.n_comp) - 1].toFixed(3) : '–'} sub={s.q2_cum ? `at ${s.suggested} comp.` : 'CV off'} />
              <Kpi label="PC1 · PC2" value={`${pct(s.r2x[0], 0)} · ${s.r2x[1] !== undefined ? pct(s.r2x[1], 0) : '–'}`} sub="explained" />
              <Kpi label="Suggested" value={s.suggested} sub="components (Q²)" />
              <Kpi label="Outliers" value={`${data.outliers.t2_99} · ${data.outliers.dmodx_99}`} sub="T² · DModX > 99%" />
              <Kpi label="Scaling" value={({ uv: 'UV', pareto: 'Par', center: 'Ctr', none: 'None' } as any)[s.scaling]} sub={s.n_passive ? `${s.n_passive} passive Y` : s.include_targets ? 'Y in fit' : 'no targets'} />
            </div>
            {s.sampled && <div className="dim" style={{ fontSize: 'var(--fs-meta)', marginTop: 8 }}>Plots show {s.n_display.toLocaleString()} of {s.n_obs.toLocaleString()} observations; lasso selects from all.</div>}
          </Card>
        )}
        {s?.warnings?.length > 0 && <Notes items={s.warnings} />}
        <GroupsPanel onContrib={() => set({ tab: 'contrib' })} />
      </div>
      <div className="mv-main">
        {stale && <StaleBar onRun={run} />}
        <div className="mv-tabs">
          <PageTabs
            value={st.tab}
            onChange={(v) => set({ tab: v })}
            options={[
              { value: 'map', label: 'Scores & loadings', icon: <ScatterChart size={13} /> },
              { value: 'biplot', label: 'Biplot', icon: <GitBranch size={13} /> },
              { value: 'variance', label: 'Variance', icon: <BarChart3 size={13} /> },
            ]}
            more={[
              { value: 'diag', label: 'Outliers', icon: <ShieldAlert size={13} /> },
              { value: 'vars', label: 'Variables', icon: <Layers size={13} /> },
              { value: 'contrib', label: 'Group contributions', icon: <Crosshair size={13} /> },
            ]}
          />
        </div>
        {!data ? (
          <Card className="plot-card" style={{ flex: 1 }} busy={busy ? 'Fitting PCA…' : null}>
            <EmptyState icon={<Activity size={26} />} title="Principal component analysis">
              Press “Fit PCA” to fit the model on all feature variables.
            </EmptyState>
          </Card>
        ) : st.tab === 'map' ? (
          <PanePair
            mode={st.mapView}
            first={
              <ScoreMap
                model="pca" stamp={data.version + ':' + s.n_comp} coords={data.scores.coords} axes={axes} axisLabels={axisLabels} labels={data.scores.labels}
                colorBy={st.colorBy} onColorBy={(v: string | null) => set({ colorBy: v })} comps={comps} onComps={(c: [number, number]) => set({ comps: c })}
                ellipse={{ eig: s.eig, t2: data.limits.t2_2_95 }} title="Score plot" sub="Observations" allow3d
                corner={<ExpandButton mode={st.mapView} which="first" onChange={(m) => set({ mapView: m })} name="score plot" />}
              />
            }
            second={
              <LoadingPlot data={data} comps={comps} axisLabels={axisLabels} st={st} set={set} theme={theme} onPick={colorFromVariable}
                corner={<ExpandButton mode={st.mapView} which="second" onChange={(m) => set({ mapView: m })} name="loading plot" />} />
            }
          />
        ) : st.tab === 'biplot' ? (
          <Biplot data={data} comps={comps} axisLabels={axisLabels} colorBy={st.colorBy} theme={theme} set={set} axes={axes} labels={st.labels} />
        ) : st.tab === 'variance' ? (
          <VarianceView data={data} theme={theme} />
        ) : st.tab === 'diag' ? (
          <DiagView data={data} colorBy={st.colorBy} setColorBy={(v: string | null) => set({ colorBy: v })} theme={theme} labels={st.labels} setLabels={(v: boolean) => set({ labels: v })} />
        ) : st.tab === 'vars' ? (
          <VariablesView data={data} comp={Math.min(st.varComp, s.n_comp - 1)} setComp={(c: number) => set({ varComp: c })} axisLabels={axisLabels} theme={theme} />
        ) : (
          <ContributionView comps={comps} axisNames={axes} />
        )}
      </div>
    </div>
  )
}

/* ------------------------------------------------------------------ loadings */
function LoadingPlot({ data, comps, axisLabels, st, set, theme, onPick, corner }: any) {
  const [a, b] = comps
  const fig = useMemo(() => {
    const t = tokens()
    const vars = data.variables
    const key = st.loadType === 'p' ? 'p' : 'corr'
    const groups: Record<string, any[]> = {}
    vars.forEach((v: any) => (groups[v.passive ? 'passive' : v.role] ||= []).push(v))
    const labelOn = st.labels && vars.length <= 80
    const allX = vars.map((v: any) => v[key][a]), allY = vars.map((v: any) => v[key][b])
    const pos = outwardPositions(allX, allY)
    const posOf: Record<string, string> = Object.fromEntries(vars.map((v: any, i: number) => [v.name, pos[i]]))
    const traces: any[] = []
    const names: Record<string, string> = { feature: 'Features', onehot: 'One-hot', target: 'Targets (in fit)', passive: 'Targets (passive)' }
    for (const [g, list] of Object.entries(groups)) {
      const color = g === 'passive' || g === 'target' ? t.accent : roleColor()[g]
      traces.push({
        type: 'scatter', mode: labelOn ? 'markers+text' : 'markers', name: names[g],
        x: list.map((v) => v[key][a]), y: list.map((v) => v[key][b]), text: list.map((v) => v.name), customdata: list.map((v) => [v.name, v.source]),
        textposition: list.map((v) => posOf[v.name]), textfont: { size: 10.5, color: g === 'passive' || g === 'target' ? t.accent : t.text2 }, cliponaxis: false,
        marker: { size: g === 'passive' || g === 'target' ? 12 : 9, color, symbol: g === 'passive' ? 'diamond' : 'circle', line: { width: 1, color: t.surface } },
        hovertemplate: `<b>%{text}</b><br>${axisLabels[a]}: %{x:.3f}<br>${axisLabels[b]}: %{y:.3f}<br>R²: %{meta}<extra>${names[g]}</extra>`,
        meta: list.map((v: any) => pct(v.r2, 0)),
      })
    }
    const shapes: any[] = []
    if (key === 'corr') {
      for (const r of [1, 0.5])
        shapes.push({ type: 'circle', x0: -r, x1: r, y0: -r, y1: r, line: { color: t.axis, width: 1, dash: r === 1 ? 'solid' : 'dot' } })
    }
    // subtle vectors from the origin
    const lines: any = { type: 'scatter', mode: 'lines', x: [] as any[], y: [] as any[], line: { color: hexToRgba(t.dark ? '#ffffff' : '#000000', 0.08), width: 1 }, hoverinfo: 'skip', showlegend: false }
    vars.forEach((v: any) => {
      lines.x.push(0, v[key][a], null)
      lines.y.push(0, v[key][b], null)
    })
    return {
      data: [lines, ...traces],
      layout: layout({
        xaxis: { title: { text: axisLabels[a] }, zeroline: true, zerolinecolor: t.axis, range: key === 'corr' ? [-1.25, 1.25] : paddedRange(allX, labelOn ? 0.3 : 0.08) },
        yaxis: { title: { text: axisLabels[b] }, zeroline: true, zerolinecolor: t.axis, range: key === 'corr' ? [-1.15, 1.15] : paddedRange(allY, labelOn ? 0.12 : 0.08), ...(key === 'corr' ? { scaleanchor: 'x' } : {}) },
        shapes, legend: { orientation: 'h', y: -0.16 }, showlegend: true, uirevision: `load-${a}-${b}-${key}`,
      }),
    }
  }, [data, a, b, st.loadType, st.labels, theme])
  return (
    <Card
      flush
      className="plot-card"
      title="Loading plot"
      sub="Variables · click one to color the scores by it"
      actions={
        <>
          <Toggle checked={st.labels} onChange={(v: boolean) => set({ labels: v })} label="Labels" />
          <Segmented size="sm" value={st.loadType} onChange={(v: any) => set({ loadType: v })} options={[{ value: 'p', label: 'Loadings' }, { value: 'corr', label: 'Correlation' }]} />
          {corner}
        </>
      }
    >
      <div className="plot-area" style={{ padding: '4px 6px 6px' }}>
        <Plot data={fig.data} layout={fig.layout} exportName="pca_loadings" onClick={(p) => p.custom && onPick(p.custom[0], p.custom[1])} />
      </div>
    </Card>
  )
}

/* ------------------------------------------------------------------ biplot */
function Biplot({ data, comps, axisLabels, colorBy, theme, set, axes, labels }: any) {
  const [a, b] = comps
  const { enc } = useColorEncoding('pca', colorBy, data.version + ':' + data.summary.n_comp)
  const fig = useMemo(() => {
    const t = tokens()
    const sc = data.scores.coords
    const xs = sc.map((r: number[]) => r[a])
    const ys = sc.map((r: number[]) => r[b])
    const maxS = Math.max(...xs.map(Math.abs), ...ys.map(Math.abs), 1e-9)
    const maxL = Math.max(...data.variables.map((v: any) => Math.hypot(v.p[a], v.p[b])), 1e-9)
    const k = (maxS / maxL) * 0.85
    const traces = coloredScatter({ x: xs, y: ys, text: data.scores.labels, enc, size: 5, xName: axisLabels[a], yName: axisLabels[b] })
    traces.forEach((tr) => (tr.marker.opacity = 0.45))
    const ann: any[] = []
    data.variables.forEach((v: any) => {
      const color = v.role === 'target' ? t.accent : v.role === 'onehot' ? t.green : t.text
      ann.push({ x: v.p[a] * k, y: v.p[b] * k, ax: 0, ay: 0, axref: 'x', ayref: 'y', xref: 'x', yref: 'y', showarrow: true, arrowhead: 2, arrowsize: 1, arrowwidth: 1.6, arrowcolor: color, text: '' })
      if (labels) ann.push({ x: v.p[a] * k * 1.08, y: v.p[b] * k * 1.08, text: v.name, showarrow: false, font: { size: 10.5, color }, xref: 'x', yref: 'y' })
    })
    return { data: traces, layout: layout({ annotations: ann, xaxis: { title: { text: axisLabels[a] }, zeroline: true }, yaxis: { title: { text: axisLabels[b] }, zeroline: true }, showlegend: enc?.type === 'categorical', legend: { orientation: 'v', x: 1.01, y: 1 } }) }
  }, [data, a, b, enc, theme, labels])
  return (
    <Card flush className="plot-card" style={{ flex: 1 }} title="Biplot" sub="Scores (points) and loadings (arrows, rescaled) in one view">
      <div className="map-toolbar">
        <Select size="sm" width={130} value={String(a)} options={axes.map((x: string, i: number) => ({ value: String(i), label: x }))} onChange={(v) => v && set({ comps: [Number(v), b] })} />
        <span className="dim">vs</span>
        <Select size="sm" width={130} value={String(b)} options={axes.map((x: string, i: number) => ({ value: String(i), label: x }))} onChange={(v) => v && set({ comps: [a, Number(v)] })} />
        <Toggle checked={labels} onChange={(v: boolean) => set({ labels: v })} label="Labels" />
      </div>
      <div className="plot-area" style={{ padding: '0 6px 6px' }}>
        <Plot data={fig.data} layout={fig.layout} exportName="pca_biplot" />
      </div>
    </Card>
  )
}

/* ------------------------------------------------------------------ variance */
function VarianceView({ data, theme }: any) {
  const s = data.summary
  const fig = useMemo(() => {
    const t = tokens()
    const x = s.r2x.map((_: any, i: number) => `PC${i + 1}`)
    const tr: any[] = [
      { type: 'bar', x, y: s.r2x, name: 'R²X per component', marker: { color: hexToRgba(t.accent, 0.8), line: { width: 0 } }, hovertemplate: '%{x}: %{y:.1%}<extra>R²X</extra>' },
      { type: 'scatter', mode: 'lines+markers', x, y: s.r2x_cum, name: 'R²X cumulative', line: { color: t.amber, width: 2.2 }, marker: { size: 8 }, hovertemplate: '%{x}: %{y:.1%}<extra>R²X cum</extra>' },
    ]
    if (s.q2_cum) tr.push({ type: 'scatter', mode: 'lines+markers', x, y: s.q2_cum, name: 'Q² cumulative (CV)', line: { color: t.blue, width: 2.2 }, marker: { size: 8, symbol: 'diamond' }, hovertemplate: '%{x}: %{y:.3f}<extra>Q² cum</extra>' })
    return {
      data: tr,
      layout: layout({
        barmode: 'overlay', showlegend: true, legend: { orientation: 'h', y: 1.04, yanchor: 'bottom' }, margin: { t: 40 },
        yaxis: { title: { text: 'Explained / predicted variation' }, tickformat: '.0%', range: [Math.min(0, ...(s.q2_cum ?? [0]).map((v: number) => Math.max(v, -0.5))), 1.05] },
        shapes: [{ type: 'line', xref: 'x', x0: s.suggested - 1 + 0.5, x1: s.suggested - 1 + 0.5, yref: 'paper', y0: 0, y1: 1, line: { color: t.text3, dash: 'dot', width: 1.2 } }],
        annotations: [{ x: s.suggested - 0.5, yref: 'paper', y: 1, text: `suggested: ${s.suggested}`, showarrow: false, xanchor: 'left', font: { size: 10.5, color: t.text3 } }],
      }),
    }
  }, [data, theme])
  const eigFig = useMemo(() => {
    const t = tokens()
    const x = s.eig.map((_: any, i: number) => `PC${i + 1}`)
    return {
      data: [{ type: 'scatter', mode: 'lines+markers', x, y: s.eig, line: { color: t.accent, width: 2 }, marker: { size: 8 }, hovertemplate: '%{x}: λ = %{y:.3f}<extra></extra>' }],
      layout: layout({ yaxis: { title: { text: 'Eigenvalue' }, rangemode: 'tozero' }, shapes: s.scaling === 'uv' ? [{ type: 'line', xref: 'paper', x0: 0, x1: 1, y0: 1, y1: 1, line: { color: t.text3, dash: 'dash', width: 1 } }] : [], showlegend: false }),
    }
  }, [data, theme])
  return (
    <div className="mv-grid2">
      <Card flush className="plot-card" title="Explained and predicted variation" sub="Bars: R²X per component · lines: cumulative R²X and cross-validated Q²">
        <div className="plot-area" style={{ padding: 6 }}><Plot data={fig.data} layout={fig.layout} exportName="pca_variance" /></div>
      </Card>
      <Card flush className="plot-card" title="Scree plot" sub={s.scaling === 'uv' ? 'Dashed line: Kaiser criterion (λ = 1)' : 'Eigenvalues'}>
        <div className="plot-area" style={{ padding: 6 }}><Plot data={eigFig.data} layout={eigFig.layout} exportName="pca_scree" /></div>
      </Card>
    </div>
  )
}

/* ------------------------------------------------------------------ diagnostics */
function DiagView({ data, colorBy, theme, labels, setLabels }: any) {
  const { enc } = useColorEncoding('pca', colorBy, data.version + ':' + data.summary.n_comp)
  const L = data.limits
  const stale = useResult('pca').stale
  const [which, setWhich] = useState<'either' | 't2' | 'dmodx'>('either')
  const [alpha, setAlpha] = useState<'99' | '95'>('99')
  const nOut = data.outliers?.[`${which}_${alpha}`] ?? 0
  const share = nOut / Math.max(1, data.summary.n_obs)
  const [confirm, setConfirm] = useState(false)
  const fig = useMemo(() => {
    const t = tokens()
    const traces = coloredScatter({ x: data.scores.t2, y: data.scores.dmodx, text: data.scores.labels, enc, xName: 'Hotelling T²', yName: 'DModX' })
    if (labels) {
      // label the observations furthest beyond the 99% limits
      const sc = (i: number) => Math.max(data.scores.t2[i] / L.t2_99, data.scores.dmodx[i] / L.dmodx_99)
      const n = data.scores.t2.length
      const idx = Array.from({ length: n }, (_, i) => i).filter((i) => n <= LABEL_ALL_MAX || sc(i) > 1).sort((i, j) => sc(j) - sc(i)).slice(0, n <= LABEL_ALL_MAX ? n : 20)
      if (idx.length)
        traces.push({
          type: 'scatter', mode: 'text', x: idx.map((i) => data.scores.t2[i]), y: idx.map((i) => data.scores.dmodx[i]), text: idx.map((i) => shortLabel(data.scores.labels[i])),
          textposition: 'top center', textfont: { size: 10.5, color: t.text2 }, hoverinfo: 'skip', showlegend: false, cliponaxis: false,
        } as any)
    }
    const lim = (v: number, axis: 'x' | 'y', dash: string, label: string) =>
      axis === 'x'
        ? { type: 'line', x0: v, x1: v, yref: 'paper', y0: 0, y1: 1, line: { color: t.text3, dash, width: 1.2 }, label: { text: label, textposition: 'end', font: { size: 10, color: t.text3 } } }
        : { type: 'line', y0: v, y1: v, xref: 'paper', x0: 0, x1: 1, line: { color: t.text3, dash, width: 1.2 }, label: { text: label, textposition: 'end', font: { size: 10, color: t.text3 } } }
    return {
      data: traces,
      layout: layout({
        xaxis: { title: { text: `Hotelling T² (${data.summary.n_comp} comp.) - distance within the model` }, rangemode: 'tozero' },
        yaxis: { title: { text: 'DModX - distance to the model' }, rangemode: 'tozero' },
        shapes: [lim(L.t2_95, 'x', 'dash', '95%'), lim(L.t2_99, 'x', 'solid', '99%'), lim(L.dmodx_95, 'y', 'dash', '95%'), lim(L.dmodx_99, 'y', 'solid', '99%')],
        showlegend: enc?.type === 'categorical', legend: { orientation: 'v', x: 1.01, y: 1 },
      }),
    }
  }, [data, enc, theme, labels])
  const top = useMemo(() => {
    const idx = data.scores.t2.map((_: any, i: number) => i)
    const score = (i: number) => Math.max(data.scores.t2[i] / L.t2_99, data.scores.dmodx[i] / L.dmodx_99)
    return idx.sort((i: number, j: number) => score(j) - score(i)).slice(0, 40).map((i: number) => ({ i, label: data.scores.labels[i], t2: data.scores.t2[i], d: data.scores.dmodx[i] }))
  }, [data])
  return (
    <div className="mv-grid2" style={{ gridTemplateColumns: 'minmax(0, 1fr) 320px' }}>
      {confirm && (
        <Modal
          title={`Exclude ${nOut.toLocaleString()} observations (${pct(share, 1)})?`}
          onClose={() => setConfirm(false)}
          width={560}
          footer={
            <>
              <div className="spacer" />
              <Button onClick={() => setConfirm(false)}>Cancel</Button>
              <Button variant="primary" onClick={() => { setConfirm(false); excludeRows({ pca: which, alpha: Number(alpha) / 100 }) }}>Exclude anyway</Button>
            </>
          }
        >
          <Notice kind="warn" title="That is more than an outlier would usually be">
            The T² and DModX limits assume one roughly normal cloud of observations. When a large share falls outside, the data usually has
            several operating states (e.g. idle and running) rather than outliers. Consider analysing one state with a row filter, colouring the
            score plot by a state variable, or excluding only the most extreme observations (lasso them into a group first).
          </Notice>
          <p className="muted" style={{ fontSize: 'var(--fs-meta)' }}>You can undo this from the notification, or restore all excluded observations in Dataset setup.</p>
        </Modal>
      )}
      <Card flush className="plot-card" title="Influence plot" sub="Top-right: extreme and poorly modelled · right: extreme within the model · top: does not fit the model">
        <div className="map-toolbar">
          <span className="lbl" style={{ fontSize: 'var(--fs-meta)', fontWeight: 700, color: 'var(--text-3)' }}>Flag</span>
          <Segmented size="sm" value={which} onChange={setWhich} options={[{ value: 'either', label: 'T² or DModX' }, { value: 't2', label: 'T²' }, { value: 'dmodx', label: 'DModX' }]} />
          <Segmented size="sm" value={alpha} onChange={setAlpha} options={[{ value: '99', label: 'beyond 99%' }, { value: '95', label: 'beyond 95%' }]} />
          <Toggle checked={labels} onChange={setLabels} label="Labels" />
          <div className="spacer" />
          <span className="dim" style={{ fontSize: 'var(--fs-meta)' }}>{nOut.toLocaleString()} obs. ({pct(share, 1)})</span>
          <Button size="sm" variant={share > 0.05 ? undefined : 'primary'} disabled={!nOut || stale} title={stale ? 'Refit the model first' : undefined}
            onClick={() => (share > 0.05 ? setConfirm(true) : excludeRows({ pca: which, alpha: Number(alpha) / 100 }))}>
            Exclude {nOut.toLocaleString()}…
          </Button>
        </div>
        <div className="plot-area" style={{ padding: 6 }}><Plot data={fig.data} layout={fig.layout} exportName="pca_outliers" /></div>
      </Card>
      <Card tight className="plot-card" title="Most unusual observations" sub="Ranked by distance relative to the 99% limits">
        <div className="tbl-wrap" style={{ flex: 1, minHeight: 0 }}>
          <table className="tbl">
            <thead>
              <tr><th>Observation</th><th className="num">T²</th><th className="num">DModX</th></tr>
            </thead>
            <tbody>
              {top.map((r: any) => (
                <tr key={r.i}>
                  <td title={r.label}>{r.label}</td>
                  <td className="num" style={r.t2 > L.t2_99 ? { color: 'var(--serious)', fontWeight: 700 } : undefined}>{fmt(r.t2)}</td>
                  <td className="num" style={r.d > L.dmodx_99 ? { color: 'var(--serious)', fontWeight: 700 } : undefined}>{fmt(r.d)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Card>
    </div>
  )
}

/* ------------------------------------------------------------------ variables */
function VariablesView({ data, comp, setComp, axisLabels, theme }: any) {
  const fig = useMemo(() => {
    const t = tokens()
    const vars = [...data.variables].sort((x: any, y: any) => Math.abs(y.p[comp]) - Math.abs(x.p[comp]))
    return {
      data: [{
        type: 'bar', x: vars.map((v: any) => v.name), y: vars.map((v: any) => v.p[comp]),
        marker: { color: vars.map((v: any) => (v.role === 'target' ? t.accent : roleColor()[v.role])), opacity: vars.map((v: any) => (v.passive ? 0.6 : 0.95)), line: { width: 0 } },
        hovertemplate: '<b>%{x}</b><br>loading %{y:.3f}<extra></extra>',
      }],
      layout: layout({ margin: { b: 110 }, xaxis: { type: 'category', tickangle: -45 }, yaxis: { title: { text: `Loading on ${axisLabels[comp]}` }, zeroline: true }, bargap: 0.3 }),
    }
  }, [data, comp, theme])
  const r2fig = useMemo(() => {
    const t = tokens()
    const vars = [...data.variables].sort((x: any, y: any) => y.r2 - x.r2)
    return {
      data: [{ type: 'bar', x: vars.map((v: any) => v.name), y: vars.map((v: any) => v.r2), marker: { color: vars.map((v: any) => (v.role === 'target' ? t.accent : roleColor()[v.role])), line: { width: 0 } }, hovertemplate: '<b>%{x}</b><br>%{y:.1%} explained<extra></extra>' }],
      layout: layout({ margin: { b: 110 }, xaxis: { type: 'category', tickangle: -45 }, yaxis: { title: { text: `Explained variance (all ${data.summary.n_comp} comp.)` }, tickformat: '.0%', range: [0, 1.02] }, bargap: 0.3 }),
    }
  }, [data, theme])
  return (
    <div className="mv-grid2">
      <Card flush className="plot-card" title="Loadings of one component" sub="Sorted by magnitude · passive targets faded" actions={<Select size="sm" width={150} value={String(comp)} options={axisLabels.map((l: string, i: number) => ({ value: String(i), label: l }))} onChange={(v) => v && setComp(Number(v))} />}>
        <div className="plot-area" style={{ padding: 6 }}><Plot data={fig.data} layout={fig.layout} exportName="pca_component_loadings" /></div>
      </Card>
      <Card flush className="plot-card" title="How well each variable is modelled" sub="R² per variable (targets: passive fit)">
        <div className="plot-area" style={{ padding: 6 }}><Plot data={r2fig.data} layout={r2fig.layout} exportName="pca_variable_r2" /></div>
      </Card>
    </div>
  )
}

export { Field }
