import { useEffect, useMemo, useState } from 'react'
import { Activity, BarChart3, Brain, CalendarClock, Clock3, LineChart, Radar, Sparkles, TrendingUp, Waves } from 'lucide-react'
import { api } from '../../lib/api'
import { durationText, timeX, useTraining } from '../../lib/jobs'
import { hexToRgba, layout, palette, tokens } from '../../lib/plot'
import { usePageState, useApp, useResult } from '../../lib/store'
import Plot from '../../components/Plot'
import { Button, Card, ChoiceCards, EmptyState, Field, Notes, NumberInput, PageTabs, RunButton, Segmented, Select, SettingsFold, Slider, StaleBar, Toggle } from '../../components/ui'
import { Kpi } from '../multivariate/shared'
import { LossPlot, numOr, TrainingCard, Verdict } from './shared'

type Mode = 'forecast' | 'softsensor'
type TsModel = 'chronos' | 'timexer'
interface Settings {
  target: string | null
  model: TsModel
  mode: Mode
  horizon: number
  lookback: number | null
  calendar: boolean
  preset: 'quick' | 'thorough'
  gaps: 'auto' | 'split' | 'sequence'
  tab: 'test' | 'horizon' | 'timeline' | 'ahead' | 'imp' | 'train'
  h: number
}
interface Info {
  torch: boolean; time_col: string | null; time_problem?: string | null; time_kind?: string; in_seconds?: boolean; time_desc?: string; calendar_possible?: boolean
  targets: string[]; step?: number; step_text?: string; n?: number; default_lookback?: Record<string, number>; segment_len?: number; n_segments?: number; auto_gaps?: string
  pretrained?: Record<'quick' | 'thorough', { ready: boolean; size_mb: number; label: string; context: number }>
}
/** TimeXer keeps the original result key; Chronos-2 results have their own. */
const keyOf = (model: TsModel, mode: string, target: string) => (model === 'timexer' ? `forecast:${mode}:${target}` : `forecast:${model}:${mode}:${target}`)
const BASE: Record<string, string> = { model: 'TimeXer', persistence: 'Persistence', seasonal: 'Same time yesterday', linear: 'Linear (ridge)' }
const modelName = (data: any) => (data?.model_info?.trained === false ? 'Chronos-2' : 'TimeXer')
const names = (data: any): Record<string, string> => ({ ...BASE, model: modelName(data) })
/** Time helpers: dates for clock time, the column's own units for numeric time; durations in steps when the unit is unknown. */
const tx = (data: any) => (v: number) => timeX(v, data.time_kind ?? 'datetime', data.time_scale ?? 1)
const xAxisOf = (data: any) => (data.time_kind === 'numeric' ? { title: { text: data.time_col } } : { type: 'date' })
const span = (steps: number, step: number, inSeconds: boolean | undefined) => (inSeconds === false ? `${steps} step${steps === 1 ? '' : 's'}` : durationText(steps * step))
const baseColor = (k: string) => ({ persistence: tokens().muted, seasonal: tokens().amber, linear: palette()[0] } as Record<string, string>)[k]

export default function ForecastPage() {
  const summary = useApp((s) => s.summary)!
  const go = useApp((s) => s.go)
  const [info, setInfo] = useState<Info | null>(null)
  const [st, set] = usePageState<Settings>('forecast', { target: null, model: 'chronos', mode: 'forecast', horizon: 12, lookback: null, calendar: true, preset: 'quick', gaps: 'auto', tab: 'test', h: 1 })
  const [infoTick, setInfoTick] = useState(0)
  useEffect(() => {
    const t = setTimeout(() => api.get<Info>(`/forecast/info?horizon=${Math.max(1, Math.round(st.horizon || 12))}&gaps=${st.gaps}`).then(setInfo).catch(() => setInfo(null)), 250)
    return () => clearTimeout(t)
  }, [summary.version, st.horizon, st.gaps, infoTick]) // infoTick: re-read the model status (downloaded?) after a run
  const targets = info?.targets ?? []
  const target = st.target && targets.includes(st.target) ? st.target : targets[0] ?? null
  const key = target ? keyOf(st.model, st.mode, target) : ''
  const otherModel: TsModel = st.model === 'chronos' ? 'timexer' : 'chronos'
  const otherKey = target ? keyOf(otherModel, st.mode, target) : ''
  const { data } = useResult<any>(key)
  const other = useResult<any>(otherKey).data
  const stale = !!data && data.version !== summary.version
  const [editing, setEditing] = useState(false)
  const { job, start, cancel } = useTraining('forecast', (r) => {
    useApp.getState().setResult(keyOf(r.model ?? 'timexer', r.mode, r.target), r)
    setEditing(false)
  })
  useEffect(() => {
    if (job === null) setInfoTick((t) => t + 1)
  }, [job === null])

  useEffect(() => {
    if (!target) return
    for (const [m, k] of [[st.model, key], [otherModel, otherKey]] as [TsModel, string][]) {
      if (useApp.getState().results[k]) continue
      api.get<{ result: any }>(`/forecast/result?mode=${st.mode}&target=${encodeURIComponent(target)}&model=${m}`).then((r) => r.result && useApp.getState().setResult(k, r.result)).catch(() => undefined)
    }
  }, [key, job === null])

  if (!info) return <Card className="plot-card" style={{ flex: 1 }}><EmptyState icon={<div className="spinner lg" />} title="Loading…" /></Card>
  if (!info.time_col || !targets.length)
    return (
      <Card className="plot-card" style={{ flex: 1, height: '100%' }}>
        <EmptyState icon={<Clock3 size={26} />} title={!info.time_col ? 'No time column' : 'No numeric target'} action={<Button variant="primary" onClick={() => go('setup')}>Open Dataset setup</Button>}>
          {!info.time_col
            ? info.time_problem || 'Time-series prediction needs a time column with one row per time point: give a date/time column, or a numeric one such as elapsed seconds, the role Time.'
            : 'Give a numeric column the Target role - it is forecast from its own history and the sensors (features), or estimated from the sensors alone.'}
        </EmptyState>
      </Card>
    )

  const step = info.step ?? 0
  const autoL = info.default_lookback?.[st.mode] ?? 0
  const horizon = Math.max(1, Math.round(st.horizon))
  const chronos = st.model === 'chronos'
  const pre = info.pretrained?.[st.preset]
  const usesHorizon = st.mode === 'forecast' || chronos
  const train = () => target && start('/forecast/train', { target, model: st.model, mode: st.mode, horizon: usesHorizon ? horizon : 1, lookback: chronos ? null : st.lookback || null, calendar: st.calendar, preset: st.preset, gaps: st.gaps })
  const mm = data?.metrics?.model
  const isF = data?.mode === 'forecast'
  const name = modelName(data)
  const tabs = data
    ? [
        { value: 'test' as const, label: 'Test period', icon: <LineChart size={13} /> },
        ...(data.horizon > 1 ? [{ value: 'horizon' as const, label: 'Error by horizon', icon: <TrendingUp size={13} /> }] : []),
        ...(data.timeline ? [{ value: 'timeline' as const, label: 'Whole timeline', icon: <Waves size={13} /> }] : []),
        ...(data.ahead ? [{ value: 'ahead' as const, label: 'Forecast ahead', icon: <CalendarClock size={13} /> }] : []),
        ...(data.importance?.length ? [{ value: 'imp' as const, label: 'What it uses', icon: <BarChart3 size={13} /> }] : []),
        ...(data.model_info?.trained !== false ? [{ value: 'train' as const, label: 'Training', icon: <Activity size={13} /> }] : []),
      ]
    : []
  // the other model's result is comparable when it was evaluated on the same test windows
  const comparable = !!data && !!other && other.mode === data.mode && other.horizon === data.horizon && other.periods?.test?.[0] === data.periods?.test?.[0]
    && other.periods?.test?.[1] === data.periods?.test?.[1]
  const tab = tabs.some((t) => t.value === st.tab) ? st.tab : 'test'
  const cmpRows: [string, any][] = data ? [...Object.entries(data.metrics), ...(comparable ? [['other', other.metrics.model] as [string, any]] : [])] : []
  const rowName = (k: string) => (k === 'other' ? modelName(other) : names(data)[k] ?? k)
  // once there is a result, the settings fold into one line so the result comes first
  const folded = !!data && !editing
  const foldLine = [
    target,
    st.mode === 'forecast' ? `forecast ${horizon} step${horizon > 1 ? 's' : ''}` : chronos ? `soft sensor, ${horizon} step${horizon > 1 ? 's' : ''} unmeasured` : 'soft sensor',
    chronos ? 'Chronos-2' : 'TimeXer',
    st.preset === 'quick' ? 'Quick' : 'Thorough',
  ]

  return (
    <div className="mv">
      <div className="mv-side">
        {job ? (
          <TrainingCard job={job} onCancel={cancel} />
        ) : (
          <Card tight>
            <RunButton label={chronos ? (data ? 'Run again' : 'Run Chronos-2') : data ? 'Retrain' : 'Train TimeXer'}
              sub={st.mode === 'forecast' ? `Forecast ${horizon} step${horizon > 1 ? 's' : ''} (${span(horizon, step, info.in_seconds)}) ahead` : chronos ? `Fill ${horizon} step${horizon > 1 ? 's' : ''} without measurement` : 'Soft sensor from the sensors'}
              busy={false} onClick={train} stale={stale} disabled={!target || !info.torch} />
            {folded && (
              <div style={{ marginTop: 14 }}>
                <SettingsFold folded summary={foldLine} onUnfold={() => setEditing(true)} />
              </div>
            )}
          </Card>
        )}
        {!folded && <Card tight>
          <div className="side-sec">
            <div className="field">
              <label>Target</label>
              <Select value={target} options={targets.map((t) => ({ value: t, label: t }))} onChange={(v) => v && set({ target: v })} />
            </div>
            <div className="field">
              <label>Task</label>
              <Segmented size="sm" value={st.mode} onChange={(v) => set({ mode: v })} options={[
                { value: 'forecast', label: 'Forecast', icon: <TrendingUp size={12} /> },
                { value: 'softsensor', label: 'Soft sensor', icon: <Radar size={12} /> },
              ]} />
              <div className="field-hint">
                {st.mode === 'forecast'
                  ? 'Predict the next values of the target from its own history and the sensors.'
                  : chronos
                    ? 'Estimate the target where it is not measured (e.g. between lab samples), from its last measured values and the sensors at the same time.'
                    : 'Estimate the target at every time point from the sensors only.'}
              </div>
            </div>
            <div className="field">
              <label>Model</label>
              <ChoiceCards value={st.model} onChange={(v) => set({ model: v })} options={[
                {
                  value: 'chronos', icon: <Sparkles size={13} />, title: 'Pre-trained Chronos-2', badge: 'recommended',
                  desc: <>No training - ready in seconds, with uncertainty bands.{pre && !pre.ready ? ` Downloads once (${pre.size_mb} MB).` : ''}</>,
                },
                { value: 'timexer', icon: <Brain size={13} />, title: 'TimeXer', desc: 'A Transformer trained on your data. Can learn patterns specific to your process, needs more data and time.' },
              ]} />
            </div>
            <div className="row" style={{ gap: 14, alignItems: 'flex-end' }}>
              {usesHorizon && (
                <Field label={st.mode === 'forecast' ? 'Horizon (steps)' : 'Steps without measurement'} hint={span(horizon, step, info.in_seconds)}>
                  <NumberInput value={st.horizon} min={1} max={500} onChange={(v) => set({ horizon: v ?? 12 })} width={90} />
                </Field>
              )}
              {!chronos && (
                <Field label="Look-back (steps)" hint={st.lookback ? span(st.lookback, step, info.in_seconds) : `auto: ${autoL} (${span(autoL, step, info.in_seconds)})`}>
                  <NumberInput value={st.lookback} min={4} max={2000} placeholder={String(autoL || '')} onChange={(v) => set({ lookback: v })} width={90} />
                </Field>
              )}
            </div>
            {(info.n_segments ?? 1) > 1 && (
              <div className="field">
                <label>Gaps in time</label>
                <Select
                  value={st.gaps}
                  onChange={(v) => v && set({ gaps: v as Settings['gaps'] })}
                  popWidth={360}
                  options={[
                    { value: 'auto', label: 'Auto', desc: info.auto_gaps === 'split' ? 'split at gaps' : 'one sequence' },
                    { value: 'split', label: 'Split at gaps', desc: 'windows stay inside one stretch (batches)' },
                    { value: 'sequence', label: 'Treat rows as one sequence', desc: 'irregular / event data' },
                  ]}
                />
              </div>
            )}
            <Toggle checked={st.calendar && info.calendar_possible !== false} disabled={info.calendar_possible === false} onChange={(v) => set({ calendar: v })} label="Time of day / weekday as inputs"
              title={info.calendar_possible === false ? 'Needs a date/time column - the time axis is numeric' : 'Adds the clock time and weekday as inputs (daily / weekly cycles)'} />
            <div className="field">
              <label>Effort</label>
              <ChoiceCards value={st.preset} onChange={(v) => set({ preset: v })} options={[
                { value: 'quick', title: 'Quick', desc: chronos ? `Chronos-2-small, ${info.pretrained?.quick.context ?? 512} steps of history - about a minute.` : 'Smaller network, up to 12,000 training windows - about 1-2 min.' },
                { value: 'thorough', title: 'Thorough', desc: chronos ? `Full Chronos-2, ${info.pretrained?.thorough.context ?? 1024} steps of history - more accurate, a few minutes.` : 'Larger network, up to 40,000 windows - several minutes.' },
              ]} />
            </div>
            <div className="side-note">
              Sampling: {info.step_text}, time axis <b>{info.time_col}</b>{info.time_kind === 'numeric' ? ` (numeric${info.in_seconds ? '' : ', unit unknown - lengths in steps'})` : ''}{(info.n_segments ?? 1) > 1
                ? (st.gaps === 'auto' ? info.auto_gaps : st.gaps) === 'split'
                  ? ` (${info.n_segments} uninterrupted stretches, typically ${span(info.segment_len ?? 0, step, info.in_seconds)} long; windows never cross a gap)`
                  : ` (${info.n_segments} short stretches bridged - the rows are treated as one ordered sequence)`
                : ''}. Evaluated on the last 15% of the time range.
            </div>
            {!info.torch && <div className="side-note" style={{ color: 'var(--serious)' }}>PyTorch is not available in this installation.</div>}
          </div>
        </Card>}
        {data && mm && (
          <Card tight title="Test period (unseen data)">
            <div className="kpis">
              <Kpi label="R² (test)" value={numOr(mm.r2)} sub={name} accent />
              <Kpi label="RMSE (test)" value={numOr(mm.rmse)} sub={`MAE ${numOr(mm.mae)}`} />
            </div>
            <Verdict rows={cmpRows.map(([k, v]) => ({ name: rowName(k), v: v.rmse }))} metric="RMSE" lowerIsBetter />
            <table className="tbl cmp-tbl" style={{ marginTop: 8 }}>
              <thead><tr><th>Test period</th><th className="num">RMSE</th><th className="num">R²</th></tr></thead>
              <tbody>
                {cmpRows.map(([k, v]) => (
                  <tr key={k} className={k === 'model' ? '' : 'muted'} style={k === 'other' ? { cursor: 'pointer' } : undefined} onClick={() => k === 'other' && set({ model: otherModel })}
                    title={k === 'linear' ? data.baseline_notes?.linear : k === 'other' ? `Your last ${modelName(other)} run on the same test period - click to show it` : undefined}>
                    <td>{rowName(k)}</td>
                    <td className="num" title={`MAE ${numOr(v.mae)}`}>{numOr(v.rmse)}</td>
                    <td className="num">{numOr(v.r2)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            <div className="side-note" style={{ marginTop: 12 }}>
              {data.model_info.architecture} · {data.model_info.params.toLocaleString()} parameters · {data.model_info.trained === false ? 'used without training' : `${data.model_info.epochs} epochs (best ${data.model_info.best_epoch})`} · {data.seconds} s
              <br />
              {data.model_info.trained === false
                ? <>Test period: {data.n_windows.test_used.toLocaleString()} of {data.n_windows.test.toLocaleString()} windows · history up to {data.lookback} steps ({span(data.lookback, data.step, data.in_seconds)})</>
                : <>Windows: {data.n_windows.train.toLocaleString()} train · {data.n_windows.val.toLocaleString()} validation · {data.n_windows.test.toLocaleString()} test · look-back {data.lookback} steps ({span(data.lookback, data.step, data.in_seconds)})</>}
            </div>
          </Card>
        )}
        {data?.notes?.length > 0 && <Notes items={data.notes} />}
      </div>
      <div className="mv-main">
        {stale && <StaleBar onRun={train} text="Dataset settings changed since this model was trained." />}
        {data && (
          <div className="mv-tabs">
            <PageTabs value={tab} onChange={(v) => set({ tab: v })} options={tabs} />
            <div className="spacer" />
            {tab === 'test' && data.horizon > 1 && (
              <div style={{ width: 260 }}>
                <Slider label={`Step ahead: ${Math.min(st.h, data.horizon)} (${span(Math.min(st.h, data.horizon), data.step, data.in_seconds)})`} value={Math.min(st.h, data.horizon)} min={1} max={data.horizon} onChange={(v) => set({ h: v })} />
              </div>
            )}
          </div>
        )}
        {!data ? (
          <Card className="plot-card" style={{ flex: 1 }}>
            <EmptyState icon={chronos ? <Sparkles size={26} /> : <Clock3 size={26} />} title={job ? 'Working…' : st.mode === 'forecast' ? `Forecast ${target}` : `Soft sensor for ${target}`}>
              {job
                ? 'This runs in the background - you can look at other pages meanwhile.'
                : chronos
                  ? 'Press Run Chronos-2. The pre-trained model predicts the last 15% of the time range (the test period) from the history before each point - no training. Simple baselines are scored on the same points so you can judge the result.'
                  : 'Press Train TimeXer. The data is split in time: the first 70% trains the model, the next 15% decides when to stop, and the last 15% is the unseen test period. Simple baselines are computed alongside.'}
            </EmptyState>
          </Card>
        ) : tab === 'test' ? (
          <TestView data={data} h={Math.min(st.h, data.horizon)} />
        ) : tab === 'horizon' ? (
          <HorizonView data={data} />
        ) : tab === 'timeline' ? (
          <TimelineView data={data} />
        ) : tab === 'ahead' ? (
          <AheadView data={data} />
        ) : tab === 'imp' ? (
          <ImportanceView data={data} />
        ) : (
          <Card flush className="plot-card" style={{ flex: 1 }} title="Training curves" sub="Mean squared error per epoch (scaled units) · the model of the best validation epoch is kept">
            <div className="plot-area" style={{ padding: 6 }}><LossPlot curves={data.history} /></div>
          </Card>
        )}
      </div>
    </div>
  )
}

function TestView({ data, h }: { data: any; h: number }) {
  const theme = useApp((s) => s.theme)
  const isF = data.mode === 'forecast'
  const fig = useMemo(() => {
    const t = tokens()
    const j = h - 1
    const tv = data.test
    const xs = tv.t_target.map((r: number[]) => tx(data)(r[j]))
    const band = tv.lo && tv.hi
      ? [
          { type: 'scatter', mode: 'lines', name: '80% interval', x: xs, y: tv.hi.map((r: number[]) => r[j]), line: { width: 0 }, hoverinfo: 'skip', showlegend: false },
          { type: 'scatter', mode: 'lines', name: '80% interval', x: xs, y: tv.lo.map((r: number[]) => r[j]), line: { width: 0 }, fill: 'tonexty', fillcolor: hexToRgba(t.accent, 0.16), hoverinfo: 'skip' },
        ]
      : []
    return {
      data: [
        ...band,
        { type: 'scattergl', mode: 'lines', name: 'Observed', x: tv.series_t.map(tx(data)), y: tv.series_y, line: { color: t.text3, width: 1.2 }, hovertemplate: '%{x}<br>observed %{y:.4g}<extra></extra>' },
        {
          type: 'scattergl', mode: xs.length < 300 ? 'lines+markers' : 'lines', name: isF ? `Forecast ${h} step${h > 1 ? 's' : ''} ahead` : h > 1 ? `Estimate ${h} steps after the last measurement` : 'Soft-sensor estimate',
          x: xs, y: tv.pred.map((r: number[]) => r[j]), line: { color: t.accent, width: 1.6 }, marker: { size: 5, color: t.accent }, hovertemplate: '%{x}<br>predicted %{y:.4g}<extra></extra>',
        },
      ],
      layout: layout({ legend: { orientation: 'h', y: 1.02, yanchor: 'bottom' }, xaxis: xAxisOf(data), yaxis: { title: { text: data.target } }, margin: { t: 36 } }),
    }
  }, [data, h, theme])
  const r = isF ? data.metrics.model.rmse_h[h - 1] : data.metrics.model.rmse
  const p = isF ? data.metrics.persistence?.rmse_h?.[h - 1] : null
  return (
    <Card flush className="plot-card" style={{ flex: 1 }} title={isF ? `Test period: forecast ${h} step${h > 1 ? 's' : ''} ahead vs observed` : 'Test period: soft-sensor estimate vs observed'}
      sub={`${tx(data)(data.periods.test[0])} → ${tx(data)(data.periods.test[1])} · RMSE ${numOr(r)}${p ? ` (persistence ${numOr(p)})` : ''} · the model never saw this period`}>
      <div className="plot-area" style={{ padding: 6 }}><Plot data={fig.data} layout={fig.layout} exportName={`timexer_test_${data.target}`} /></div>
    </Card>
  )
}

function HorizonView({ data }: { data: any }) {
  const theme = useApp((s) => s.theme)
  const fig = useMemo(() => {
    const t = tokens()
    const steps = data.in_seconds === false
    const hours = !steps && data.horizon * data.step > 3 * 3600
    const x = data.metrics.model.rmse_h.map((_: any, i: number) => (steps ? i + 1 : ((i + 1) * data.step) / (hours ? 3600 : 60)))
    const nm = names(data)
    const traces = Object.entries(data.metrics).map(([k, v]: any) => ({
      type: 'scatter', mode: 'lines+markers', name: nm[k] ?? k, x, y: v.rmse_h,
      line: { color: k === 'model' ? t.accent : baseColor(k) ?? t.text3, width: k === 'model' ? 2.8 : 1.8, dash: k === 'model' ? 'solid' : 'dot' }, marker: { size: k === 'model' ? 6 : 4 },
      hovertemplate: `${nm[k] ?? k}<br>%{x:.3g} ${steps ? 'steps' : hours ? 'h' : 'min'} ahead: RMSE %{y:.4g}<extra></extra>`,
    }))
    return { data: traces, layout: layout({ legend: { orientation: 'h', y: 1.02, yanchor: 'bottom' }, xaxis: { title: { text: steps ? 'Steps ahead' : hours ? 'Hours ahead' : 'Minutes ahead' } }, yaxis: { title: { text: 'RMSE on the test period' }, rangemode: 'tozero' }, margin: { t: 36 } }) }
  }, [data, theme])
  return (
    <Card flush className="plot-card" style={{ flex: 1 }} title="Error by forecast horizon" sub={`Lower is better · ${modelName(data)} is only worth using where its line is below the baselines`}>
      <div className="plot-area" style={{ padding: 6 }}><Plot data={fig.data} layout={fig.layout} exportName={`timexer_horizon_${data.target}`} /></div>
    </Card>
  )
}

function TimelineView({ data }: { data: any }) {
  const theme = useApp((s) => s.theme)
  const fig = useMemo(() => {
    const t = tokens()
    const tl = data.timeline
    const x = tl.t.map(tx(data))
    const band = (k: string, color: string) => ({ type: 'rect', xref: 'x', yref: 'paper', x0: tx(data)(data.periods[k][0]), x1: tx(data)(data.periods[k][1]), y0: 0, y1: 1, fillcolor: color, line: { width: 0 }, layer: 'below' })
    return {
      data: [
        { type: 'scattergl', mode: 'lines', name: 'Observed', x, y: tl.actual, line: { color: t.text3, width: 1.1 }, hovertemplate: '%{x}<br>observed %{y:.4g}<extra></extra>' },
        { type: 'scattergl', mode: 'lines', name: 'Soft-sensor estimate', x, y: tl.estimate, line: { color: t.accent, width: 1.3 }, hovertemplate: '%{x}<br>estimate %{y:.4g}<extra></extra>' },
      ],
      layout: layout({
        legend: { orientation: 'h', y: 1.02, yanchor: 'bottom' }, xaxis: xAxisOf(data), yaxis: { title: { text: data.target } }, margin: { t: 36 },
        shapes: [band('val', hexToRgba(t.muted, 0.25)), band('test', hexToRgba(t.accent, 0.1))],
        annotations: [
          { xref: 'x', yref: 'paper', x: tx(data)(data.periods.val[0]), y: 1, text: 'validation', showarrow: false, xanchor: 'left', yanchor: 'top', font: { size: 10, color: t.text3 } },
          { xref: 'x', yref: 'paper', x: tx(data)(data.periods.test[0]), y: 1, text: 'test', showarrow: false, xanchor: 'left', yanchor: 'top', font: { size: 10, color: t.text3 } },
        ],
      }),
    }
  }, [data, theme])
  const nw = data.timeline.n_without_target
  return (
    <Card flush className="plot-card" style={{ flex: 1 }} title="Soft-sensor estimate over the whole timeline"
      sub={`Training period unshaded, validation grey, test teal${nw ? ` · ${nw.toLocaleString()} time points have no measured target - the estimate fills them` : ''}`}>
      <div className="plot-area" style={{ padding: 6 }}><Plot data={fig.data} layout={fig.layout} exportName={`softsensor_${data.target}`} /></div>
    </Card>
  )
}

function AheadView({ data }: { data: any }) {
  const theme = useApp((s) => s.theme)
  const fig = useMemo(() => {
    const t = tokens()
    const a = data.ahead
    const lastT = a.hist_t[a.hist_t.length - 1]
    const lastY = a.hist_y[a.hist_y.length - 1]
    const band = a.lo && a.hi
      ? [
          { type: 'scatter', mode: 'lines', x: [lastT, ...a.t].map(tx(data)), y: [lastY, ...a.hi], line: { width: 0 }, hoverinfo: 'skip', showlegend: false },
          { type: 'scatter', mode: 'lines', name: '80% interval', x: [lastT, ...a.t].map(tx(data)), y: [lastY, ...a.lo], line: { width: 0 }, fill: 'tonexty', fillcolor: hexToRgba(t.accent, 0.16), hoverinfo: 'skip' },
        ]
      : []
    return {
      data: [
        ...band,
        { type: 'scatter', mode: 'lines', name: 'History', x: a.hist_t.map(tx(data)), y: a.hist_y, line: { color: t.text3, width: 1.4 }, hovertemplate: '%{x}<br>%{y:.4g}<extra></extra>' },
        { type: 'scatter', mode: 'lines+markers', name: 'Forecast', x: [a.hist_t[a.hist_t.length - 1], ...a.t].map(tx(data)), y: [a.hist_y[a.hist_y.length - 1], ...a.y], line: { color: t.accent, width: 2.4 }, marker: { size: 5 }, hovertemplate: '%{x}<br>forecast %{y:.4g}<extra></extra>' },
      ],
      layout: layout({ legend: { orientation: 'h', y: 1.02, yanchor: 'bottom' }, xaxis: xAxisOf(data), yaxis: { title: { text: data.target } }, margin: { t: 36 },
        shapes: [{ type: 'line', xref: 'x', yref: 'paper', x0: tx(data)(a.hist_t[a.hist_t.length - 1]), x1: tx(data)(a.hist_t[a.hist_t.length - 1]), y0: 0, y1: 1, line: { color: t.text3, dash: 'dot', width: 1 } }] }),
    }
  }, [data, theme])
  return (
    <Card flush className="plot-card" style={{ flex: 1 }} title="Forecast beyond the data" sub={`The next ${data.horizon} steps (${span(data.horizon, data.step, data.in_seconds)}) · typical error at the last step in the test period: RMSE ${numOr(data.metrics.model.rmse_h[data.horizon - 1])}${data.ahead.lo ? ' · shaded: 80% interval' : ''}`}>
      <div className="plot-area" style={{ padding: 6 }}><Plot data={fig.data} layout={fig.layout} exportName={`forecast_ahead_${data.target}`} /></div>
    </Card>
  )
}

function ImportanceView({ data }: { data: any }) {
  const theme = useApp((s) => s.theme)
  const fig = useMemo(() => {
    const t = tokens()
    const imp = data.importance.slice(0, 30)
    const color = (r: any) => (r.own ? t.blue : r.calendar ? t.amber : t.accent)
    const hasAtt = imp.some((r: any) => r.attention !== null && r.attention !== undefined)
    return {
      data: [
        { type: 'bar', name: 'RMSE increase when scrambled', x: imp.map((r: any) => r.name), y: imp.map((r: any) => r.value * 100), marker: { color: imp.map(color), line: { width: 0 } }, hovertemplate: '<b>%{x}</b><br>+%{y:.1f}% RMSE<extra></extra>' },
        { type: 'scatter', mode: 'markers', name: 'Cross-attention', visible: hasAtt, x: imp.map((r: any) => r.name), y: imp.map((r: any) => (r.attention === null || r.attention === undefined ? null : r.attention * 100)), yaxis: 'y2', marker: { symbol: 'diamond', size: 9, color: t.orange, line: { width: 1, color: t.surface } }, hovertemplate: '<b>%{x}</b><br>attention %{y:.1f}%<extra></extra>' },
      ],
      layout: layout({
        margin: { b: 130, r: 60 }, bargap: 0.3, legend: { orientation: 'h', y: 1.02, yanchor: 'bottom' }, xaxis: { type: 'category', tickangle: -45 },
        yaxis: { title: { text: 'Test RMSE increase (%)' }, zeroline: true }, yaxis2: { title: { text: 'Attention share (%)' }, overlaying: 'y', side: 'right', showgrid: false, rangemode: 'tozero' },
      }),
    }
  }, [data, theme])
  return (
    <Card flush className="plot-card" style={{ flex: 1 }} title="What the model relies on"
      sub={`Bars: how much the test error grows when an input series is scrambled (teal: sensors, yellow: calendar, dark teal: the target's own history).${data.model_info?.trained === false ? '' : ' Red diamonds: average cross-attention of the target token on each sensor.'}`}>
      <div className="plot-area" style={{ padding: 6 }}><Plot data={fig.data} layout={fig.layout} exportName={`timexer_importance_${data.target}`} /></div>
    </Card>
  )
}
