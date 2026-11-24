import { useEffect, useMemo, useState } from 'react'
import { BarChart3, Crosshair, GitCompare, ScatterChart, Target, Waypoints } from 'lucide-react'
import { api } from '../../lib/api'
import { runBusy, usePageState, useApp, useResult } from '../../lib/store'
import { fmt, pct } from '../../lib/format'
import { hexToRgba, layout, tokens } from '../../lib/plot'
import Plot from '../../components/Plot'
import { Button, Card, EmptyState, MultiSelect, Notes, PageTabs, RunButton, Segmented, Select, SettingsFold, Slider, StaleBar, Toggle } from '../../components/ui'
import { GroupsPanel, Kpi, outwardPositions, paddedRange, ScoreMap } from './shared'
import { CvSelect, cvBody, cvLabel, cvShort } from '../predict/shared'

interface PLSSettings {
  targets: string[]
  auto: boolean
  nComp: number
  tab: 'pred' | 'coef' | 'vip' | 'scores' | 'weights' | 'summary'
  y: number
  cv: boolean
  rawCoef: boolean
  colorBy: string | null
  comps: [number, number]
  labels: boolean
  cvScheme: string
}


export default function PLSPage() {
  const summary = useApp((s) => s.summary)!
  const busy = useApp((s) => s.busy.pls)
  const theme = useApp((s) => s.theme)
  const go = useApp((s) => s.go)
  const targets = summary.columns.filter((c) => c.config.role === 'target')
  const [st, set] = usePageState<PLSSettings>('pls', { targets: [], auto: true, nComp: 2, tab: 'pred', y: 0, cv: true, rawCoef: false, colorBy: null, comps: [0, 1], labels: true, cvScheme: 'auto' })
  const { data, stale } = useResult<any>('pls')
  const chosen = st.targets.filter((t) => targets.some((c) => c.name === t))
  const [editing, setEditing] = useState(false)

  const run = () =>
    runBusy('pls', 'Fitting PLS…', async () => {
      const d = await api.post<any>('/pls/run', { targets: chosen.length ? chosen : null, n_comp: st.auto ? null : st.nComp, ...cvBody(st.cvScheme) })
      useApp.getState().setResult('pls', d)
      set({ y: 0, comps: [0, Math.min(1, d.summary.n_comp - 1)] })
      setEditing(false)
    })
  useEffect(() => {
    if (!data && targets.length && summary.matrix.ok && !busy) run()
  }, [])

  if (!targets.length)
    return (
      <Card className="plot-card" style={{ flex: 1, height: '100%' }}>
        <EmptyState icon={<Target size={26} />} title="No target variables yet" action={<Button variant="primary" onClick={() => go('setup')}>Open Dataset setup</Button>}>
          PLS regression predicts one or more targets (Y) from the features (X). Give a column the Target role to enable it - categorical targets become PLS-DA.
        </EmptyState>
      </Card>
    )

  const s = data?.summary
  const yv = data?.y_vars?.[Math.min(st.y, (data?.y_vars?.length ?? 1) - 1)]
  const yIdx = Math.min(st.y, (data?.y_vars?.length ?? 1) - 1)
  const axes = s ? Array.from({ length: s.n_comp }, (_, i) => `t${i + 1}`) : []
  const comps: [number, number] = s ? [Math.min(st.comps[0], s.n_comp - 1), Math.min(st.comps[1], s.n_comp - 1)] : [0, 1]
  const yOpts = (data?.y_vars ?? []).map((y: any, i: number) => ({ value: String(i), label: y.name }))

  return (
    <div className="mv">
      <div className="mv-side">
        <Card tight>
          <RunButton label={data ? 'Refit PLS' : 'Fit PLS'} sub={`${chosen.length || targets.length} target(s) from ${(summary.matrix.n_features ?? 0) + (summary.matrix.n_onehot ?? 0)} features`} busy={!!busy} onClick={run} stale={stale} disabled={!summary.matrix.ok} />
          <div style={{ marginTop: 14 }}>
          <SettingsFold
            folded={!!data && !editing}
            onUnfold={() => setEditing(true)}
            summary={[chosen.length ? chosen.join(', ') : 'All targets', st.auto ? 'Components by CV' : `${st.nComp} components`, cvLabel(st.cvScheme)]}
          >
          <div className="side-sec">
            <div className="field">
              <label>Targets (Y)</label>
              <MultiSelect values={chosen} options={targets.map((t) => ({ value: t.name, label: t.name, desc: t.config.kind }))} onChange={(v) => set({ targets: v })} placeholder="All targets" />
            </div>
            <Toggle checked={st.auto} onChange={(v) => set({ auto: v })} label="Choose components by cross-validation" />
            {!st.auto && <Slider label="Components" value={st.nComp} min={1} max={10} onChange={(v) => set({ nComp: v })} />}
            <CvSelect value={st.cvScheme} onChange={(v) => set({ cvScheme: v })} />
          </div>
          </SettingsFold>
          </div>
        </Card>
        {s && (
          <Card tight title="Model">
            <div className="kpis">
              <Kpi label="R²Y (cum)" value={s.r2y_cum[s.n_comp - 1].toFixed(3)} sub="fit" accent />
              <Kpi label="Q² (cum)" value={s.q2_cum[s.n_comp - 1].toFixed(3)} sub={cvShort(s.cv_scheme, s.cv_folds)} />
              <Kpi label="Components" value={s.n_comp} sub={s.auto ? 'chosen by Q²' : 'fixed'} />
              <Kpi label="R²X (cum)" value={pct(s.r2x_cum[s.n_comp - 1], 1)} sub="X explained" />
            </div>
            <table className="tbl" style={{ marginTop: 12 }}>
              <thead>
                <tr><th>Target</th><th className="num">R²</th><th className="num">Q²</th><th className="num">RMSECV</th></tr>
              </thead>
              <tbody>
                {data.y_vars.map((y: any, i: number) => (
                  <tr key={y.name} className={i === yIdx ? 'on' : ''} style={{ cursor: 'pointer' }} onClick={() => set({ y: i })}>
                    <td title={y.name}>{y.name}</td>
                    <td className="num">{fmt(y.r2)}</td>
                    <td className="num" style={{ color: y.q2 < 0.5 ? 'var(--serious)' : undefined }}>{fmt(y.q2)}</td>
                    <td className="num">{fmt(y.rmsecv)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </Card>
        )}
        {s?.notes?.length > 0 && <Notes items={s.notes} />}
        <GroupsPanel />
      </div>
      <div className="mv-main">
        {stale && <StaleBar onRun={run} />}
        <div className="mv-tabs">
          <PageTabs
            value={st.tab}
            onChange={(v) => set({ tab: v })}
            options={[
              { value: 'pred', label: 'Observed vs predicted', icon: <Crosshair size={13} /> },
              { value: 'coef', label: 'Coefficients', icon: <BarChart3 size={13} /> },
              { value: 'vip', label: 'VIP', icon: <Target size={13} /> },
              { value: 'scores', label: 'Scores', icon: <ScatterChart size={13} /> },
              { value: 'weights', label: 'Weights w*c', icon: <Waypoints size={13} /> },
              { value: 'summary', label: 'R² / Q²', icon: <GitCompare size={13} /> },
            ]}
          />
          <div className="spacer" />
          {data && ['pred', 'coef'].includes(st.tab) && data.y_vars.length > 1 && <Select size="sm" width={180} value={String(yIdx)} options={yOpts} onChange={(v) => v && set({ y: Number(v) })} />}
        </div>
        {!data ? (
          <Card className="plot-card" style={{ flex: 1 }} busy={busy ? 'Fitting PLS…' : null}>
            <EmptyState icon={<Target size={26} />} title="PLS regression">Press “Fit PLS” to fit the model.</EmptyState>
          </Card>
        ) : st.tab === 'pred' ? (
          <PredView data={data} yIdx={yIdx} cv={st.cv} setCv={(v: boolean) => set({ cv: v })} theme={theme} />
        ) : st.tab === 'coef' ? (
          <CoefView data={data} yIdx={yIdx} raw={st.rawCoef} setRaw={(v: boolean) => set({ rawCoef: v })} theme={theme} />
        ) : st.tab === 'vip' ? (
          <VipView data={data} theme={theme} />
        ) : st.tab === 'scores' ? (
          <div style={{ flex: 1, display: 'flex', minHeight: 0 }}>
            <ScoreMap
              model="pls" stamp={`${data.version}-${s.n_comp}-${s.r2y_cum[s.n_comp - 1]}`} coords={data.scores.t} axes={axes} labels={data.scores.labels}
              colorBy={st.colorBy ?? yv?.source ?? null} onColorBy={(v: string | null) => set({ colorBy: v })} comps={comps} onComps={(c: [number, number]) => set({ comps: c })}
              title="X-scores" sub="Observations in the PLS model space (colored by the target by default)"
            />
          </div>
        ) : st.tab === 'weights' ? (
          <WeightsView data={data} comps={comps} set={set} theme={theme} labels={st.labels} />
        ) : (
          <SummaryView data={data} theme={theme} />
        )}
      </div>
    </div>
  )
}

function PredView({ data, yIdx, cv, setCv, theme }: any) {
  const y = data.y_vars[yIdx]
  const fig = useMemo(() => {
    const t = tokens()
    const obs = (cv ? data.pred.cv_observed : data.pred.observed).map((r: number[]) => r[yIdx])
    const pred = (cv ? data.pred.cv_pred : data.pred.fitted).map((r: number[]) => r[yIdx])
    const fin = [...obs, ...pred].filter((v: any) => v !== null)
    const lo = Math.min(...fin)
    const hi = Math.max(...fin)
    const pad = (hi - lo) * 0.04
    return {
      data: [
        { type: 'scatter', mode: 'lines', x: [lo - pad, hi + pad], y: [lo - pad, hi + pad], line: { color: t.text3, dash: 'dash', width: 1.2 }, hoverinfo: 'skip', showlegend: false },
        { type: 'scattergl', mode: 'markers', x: obs, y: pred, marker: { color: t.accent, size: obs.length > 5000 ? 4 : 6, opacity: 0.7, line: { width: 0 } }, hovertemplate: 'observed %{x:.4g}<br>predicted %{y:.4g}<extra></extra>', showlegend: false },
      ],
      layout: layout({ xaxis: { title: { text: `Observed ${y.name}` } }, yaxis: { title: { text: `${cv ? 'Cross-validated prediction' : 'Fitted'} ${y.name}` }, scaleanchor: 'x' } }),
    }
  }, [data, yIdx, cv, theme])
  return (
    <Card
      flush className="plot-card" style={{ flex: 1 }}
      title={`${y.name}: observed vs predicted`}
      sub={`R² ${fmt(y.r2)} · Q² ${fmt(y.q2)} · RMSEE ${fmt(y.rmsee)} · RMSECV ${fmt(y.rmsecv)}`}
      actions={<Segmented size="sm" value={cv ? 'cv' : 'fit'} onChange={(v) => setCv(v === 'cv')} options={[{ value: 'cv', label: 'Cross-validated' }, { value: 'fit', label: 'Fitted' }]} />}
    >
      <div className="plot-area" style={{ padding: 6 }}><Plot data={fig.data} layout={fig.layout} exportName={`pls_pred_${y.name}`} /></div>
    </Card>
  )
}

function CoefView({ data, yIdx, raw, setRaw, theme }: any) {
  const y = data.y_vars[yIdx]
  const fig = useMemo(() => {
    const t = tokens()
    const coef = raw ? y.coef_raw : y.coef
    const idx = data.x_vars.map((_: any, i: number) => i).sort((a: number, b: number) => Math.abs(coef[b]) - Math.abs(coef[a]))
    return {
      data: [{
        type: 'bar', x: idx.map((i: number) => data.x_vars[i].name), y: idx.map((i: number) => coef[i]),
        marker: { color: idx.map((i: number) => (coef[i] >= 0 ? t.pos : t.neg)), line: { width: 0 } },
        hovertemplate: '<b>%{x}</b><br>%{y:.4g}<extra></extra>',
      }],
      layout: layout({ margin: { b: 110 }, bargap: 0.3, xaxis: { type: 'category', tickangle: -45 }, yaxis: { title: { text: raw ? `Coefficient (original units of ${y.name} per unit)` : 'Scaled coefficient' }, zeroline: true } }),
    }
  }, [data, yIdx, raw, theme])
  return (
    <Card flush className="plot-card" style={{ flex: 1 }} title={`Regression coefficients for ${y.name}`} sub="Teal increases, red decreases the prediction · sorted by magnitude"
      actions={<Segmented size="sm" value={raw ? 'raw' : 'scaled'} onChange={(v) => setRaw(v === 'raw')} options={[{ value: 'scaled', label: 'Scaled' }, { value: 'raw', label: 'Original units' }]} />}>
      <div className="plot-area" style={{ padding: 6 }}><Plot data={fig.data} layout={fig.layout} exportName={`pls_coef_${y.name}`} /></div>
    </Card>
  )
}

function VipView({ data, theme }: any) {
  const fig = useMemo(() => {
    const t = tokens()
    const idx = data.x_vars.map((_: any, i: number) => i).sort((a: number, b: number) => data.vip[b] - data.vip[a])
    return {
      data: [{
        type: 'bar', x: idx.map((i: number) => data.x_vars[i].name), y: idx.map((i: number) => data.vip[i]),
        marker: { color: idx.map((i: number) => (data.vip[i] >= 1 ? t.accent : t.muted)), line: { width: 0 } },
        hovertemplate: '<b>%{x}</b><br>VIP %{y:.3f}<extra></extra>',
      }],
      layout: layout({ margin: { b: 110 }, bargap: 0.3, xaxis: { type: 'category', tickangle: -45 }, yaxis: { title: { text: 'VIP' }, rangemode: 'tozero' }, shapes: [{ type: 'line', xref: 'paper', x0: 0, x1: 1, y0: 1, y1: 1, line: { color: t.text3, dash: 'dash', width: 1.2 } }] }),
    }
  }, [data, theme])
  return (
    <Card flush className="plot-card" style={{ flex: 1 }} title="Variable importance in projection (VIP)" sub="Variables above 1 (teal) are important for predicting all targets">
      <div className="plot-area" style={{ padding: 6 }}><Plot data={fig.data} layout={fig.layout} exportName="pls_vip" /></div>
    </Card>
  )
}

function WeightsView({ data, comps, set, theme, labels }: any) {
  const [a, b] = comps
  const fig = useMemo(() => {
    const t = tokens()
    const W = data.weights.wstar
    const C = data.weights.c
    const traces: any[] = []
    const allX = [...W.map((r: number[]) => r[a]), ...C.map((r: number[]) => r[a])]
    const allY = [...W.map((r: number[]) => r[b]), ...C.map((r: number[]) => r[b])]
    const posAll = outwardPositions(allX, allY)
    const pos = posAll.slice(0, W.length)
    const byRole: Record<string, number[]> = {}
    data.x_vars.forEach((v: any, i: number) => (byRole[v.role] ||= []).push(i))
    for (const [role, idx] of Object.entries(byRole))
      traces.push({
        type: 'scatter', mode: labels && idx.length <= 80 ? 'markers+text' : 'markers', name: role === 'onehot' ? 'One-hot (X)' : 'Features (X)',
        x: idx.map((i) => W[i][a]), y: idx.map((i) => W[i][b]), text: idx.map((i) => data.x_vars[i].name), textposition: idx.map((i) => pos[i]), textfont: { size: 10.5, color: t.text2 }, cliponaxis: false,
        marker: { size: 9, color: role === 'onehot' ? t.green : t.blue, line: { width: 1, color: t.surface } }, hovertemplate: '<b>%{text}</b><br>w* %{x:.3f}, %{y:.3f}<extra></extra>',
      })
    traces.push({
      type: 'scatter', mode: labels ? 'markers+text' : 'markers', name: 'Targets (Y)', x: C.map((r: number[]) => r[a]), y: C.map((r: number[]) => r[b]), text: data.y_vars.map((y: any) => y.name),
      textposition: posAll.slice(W.length), textfont: { size: 11.5, color: t.accent }, cliponaxis: false, marker: { size: 13, color: t.accent, symbol: 'diamond', line: { width: 1, color: t.surface } },
      hovertemplate: '<b>%{text}</b><br>c %{x:.3f}, %{y:.3f}<extra></extra>',
    })
    return { data: traces, layout: layout({ xaxis: { title: { text: `w*c[${a + 1}]` }, zeroline: true, range: paddedRange(allX, labels ? 0.3 : 0.08) }, yaxis: { title: { text: `w*c[${b + 1}]` }, zeroline: true, range: paddedRange(allY, labels ? 0.12 : 0.08) }, legend: { orientation: 'h', y: -0.15 } }) }
  }, [data, a, b, theme, labels])
  const opts = Array.from({ length: data.summary.n_comp }, (_, i) => ({ value: String(i), label: `Component ${i + 1}` }))
  return (
    <Card flush className="plot-card" style={{ flex: 1 }} title="Weights plot (w* and c)" sub="X variables close to a target are positively related to it; opposite side = negative"
      actions={<>
        <Toggle checked={labels} onChange={(v: boolean) => set({ labels: v })} label="Labels" />
        {data.summary.n_comp > 1 && <>
          <Select size="sm" width={140} value={String(a)} options={opts} onChange={(v) => v && set({ comps: [Number(v), b] })} />
          <Select size="sm" width={140} value={String(b)} options={opts} onChange={(v) => v && set({ comps: [a, Number(v)] })} />
        </>}
      </>}>
      <div className="plot-area" style={{ padding: 6 }}><Plot data={fig.data} layout={fig.layout} exportName="pls_weights" /></div>
    </Card>
  )
}

function SummaryView({ data, theme }: any) {
  const s = data.summary
  const fig = useMemo(() => {
    const t = tokens()
    const allX = s.q2_cum_all.map((_: any, i: number) => `${i + 1}`)
    const x = s.r2y_cum.map((_: any, i: number) => `${i + 1}`)
    return {
      data: [
        { type: 'bar', x, y: s.r2y_cum, name: 'R²Y (cum)', marker: { color: hexToRgba(t.accent, 0.85) }, hovertemplate: '%{x} comp: %{y:.3f}<extra>R²Y</extra>' },
        { type: 'scatter', mode: 'lines+markers', x: allX, y: s.q2_cum_all, name: 'Q² (cum, CV)', line: { color: t.blue, width: 2.2 }, marker: { size: allX.map((v: string) => (Number(v) === s.n_comp ? 13 : 7)), symbol: 'diamond' }, hovertemplate: '%{x} comp: %{y:.3f}<extra>Q²</extra>' },
        { type: 'scatter', mode: 'lines+markers', x, y: s.r2x_cum, name: 'R²X (cum)', line: { color: t.amber, width: 2, dash: 'dot' }, marker: { size: 6 }, hovertemplate: '%{x} comp: %{y:.3f}<extra>R²X</extra>' },
      ],
      layout: layout({ xaxis: { title: { text: 'Number of components' }, type: 'category' }, yaxis: { range: [Math.min(0, ...s.q2_cum_all), 1.05], title: { text: 'Cumulative' } }, legend: { orientation: 'h', y: 1.04, yanchor: 'bottom' }, margin: { t: 40 } }),
    }
  }, [data, theme])
  return (
    <Card flush className="plot-card" style={{ flex: 1 }} title="Model complexity" sub="Q² is computed for up to 10 components; the chosen model is highlighted">
      <div className="plot-area" style={{ padding: 6 }}><Plot data={fig.data} layout={fig.layout} exportName="pls_summary" /></div>
    </Card>
  )
}
