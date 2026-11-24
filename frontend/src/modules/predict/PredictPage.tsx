import { useEffect, useMemo, useState } from 'react'
import { Activity, BarChart3, Brain, Clock3, Crosshair, Grid3x3, Sparkles, Spline, Target, Trees } from 'lucide-react'
import { api } from '../../lib/api'
import { timeX, useTraining } from '../../lib/jobs'
import { hexToRgba, layout, tokens } from '../../lib/plot'
import { usePageState, useApp, useResult } from '../../lib/store'
import Plot from '../../components/Plot'
import { Button, Card, ChoiceCards, EmptyState, Notes, PageTabs, RunButton, Segmented, Select, SettingsFold, StaleBar } from '../../components/ui'
import { Kpi } from '../multivariate/shared'
import { CvSelect, cvBody, cvLabel, LossPlot, numOr, TrainingCard, Verdict } from './shared'

type Model = 'icl' | 'nn' | 'gbm'
type Task = 'auto' | 'regression' | 'classification'
interface Settings {
  target: string | null
  model: Model
  task: Task
  preset: 'quick' | 'thorough'
  tab: 'pred' | 'time' | 'imp' | 'curves' | 'train'
  showPls: boolean
  cv: string
}
interface PretrainedState { ready: boolean; size_mb: number }
interface Info { n_rows: number; ram_gb: number; pretrained: { classification: PretrainedState; regression: PretrainedState } }
const MODELS: Model[] = ['icl', 'nn', 'gbm']
const MODEL_NAME: Record<Model, string> = { icl: 'Pre-trained TabICLv2', nn: 'Neural network (TabM)', gbm: 'Gradient boosting' }
const SHORT: Record<Model, string> = { icl: 'TabICLv2', nn: 'Neural net', gbm: 'Boosting' }
const ICL_ROWS = 50000 // above this the pre-trained model only sees a sample - gradient boosting uses all rows
const keyOf = (model: string, target: string) => `predict:${model}:${target}`

export default function PredictPage() {
  const summary = useApp((s) => s.summary)!
  const go = useApp((s) => s.go)
  const targets = summary.columns.filter((c) => c.config.role === 'target')
  const [st, set] = usePageState<Settings>('predict', { target: null, model: 'icl', task: 'auto', preset: 'quick', tab: 'pred', showPls: false, cv: 'auto' })
  const [info, setInfo] = useState<Info | null>(null)
  const target = st.target && targets.some((t) => t.name === st.target) ? st.target : targets[0]?.name ?? null
  const key = target ? keyOf(st.model, target) : ''
  const { data } = useResult<any>(key)
  const results = useApp((s) => s.results)
  const others = target ? MODELS.filter((m) => m !== st.model).map((m) => results[keyOf(m, target)]?.data).filter(Boolean) : []
  const stale = !!data && data.version !== summary.version
  const [editing, setEditing] = useState(false)
  const { job, start, cancel } = useTraining('predict', (r) => {
    useApp.getState().setResult(keyOf(r.model, r.target), r)
    setEditing(false)
  })

  useEffect(() => {
    api.get<Info>('/predict/info').then(setInfo).catch(() => setInfo(null))
  }, [summary.version, job === null])

  // results computed earlier (e.g. while another page was open) live in the engine - fetch them
  useEffect(() => {
    if (!target) return
    for (const m of MODELS) {
      const k = keyOf(m, target)
      if (useApp.getState().results[k]) continue
      api.get<{ result: any }>(`/predict/result?model=${m}&target=${encodeURIComponent(target)}`).then((r) => r.result && useApp.getState().setResult(k, r.result)).catch(() => undefined)
    }
  }, [target, job === null])

  if (!targets.length)
    return (
      <Card className="plot-card" style={{ flex: 1, height: '100%' }}>
        <EmptyState icon={<Target size={26} />} title="No target variables yet" action={<Button variant="primary" onClick={() => go('setup')}>Open Dataset setup</Button>}>
          A neural network or gradient boosting predicts a target from the features of the same row. Give a column the Target role - numeric targets are regression, categorical ones classification.
        </EmptyState>
      </Card>
    )

  const tInfo = targets.find((t) => t.name === target)
  const numericTarget = !!tInfo && (tInfo.config.kind === 'numeric' || tInfo.config.kind === 'datetime')
  const task = st.task === 'classification' || !numericTarget ? 'classification' : 'regression'
  const pre = info?.pretrained?.[task]
  const many = (info?.n_rows ?? 0) > ICL_ROWS
  const train = () => target && start('/predict/train', { target, model: st.model, task, preset: st.preset, ...cvBody(st.cv) })
  const m = data?.metrics?.model
  const pls = data?.metrics?.pls
  const isReg = data?.task === 'regression'
  const hasTime = !!data?.pred?.t
  const tab = st.tab === 'time' && !hasTime ? 'pred' : st.tab === 'train' && data?.model !== 'nn' ? 'pred' : st.tab
  // once there is a result, the settings fold into one line so the result comes first
  const folded = !!data && !editing
  const foldLine = [target, task === 'regression' ? 'a number' : 'a category', MODEL_NAME[st.model], st.preset === 'quick' ? 'Quick' : 'Thorough', cvLabel(st.cv)]

  return (
    <div className="mv">
      <div className="mv-side">
        {job ? (
          <TrainingCard job={job} onCancel={cancel} />
        ) : (
          <Card tight>
            <RunButton label={st.model === 'icl' ? (data ? 'Run again' : 'Run model') : data ? 'Retrain' : 'Train model'}
              sub={`${MODEL_NAME[st.model]} · ${task === 'regression' ? 'predicts a number' : 'predicts a category'}`} busy={false} onClick={train} stale={stale} disabled={!summary.matrix.ok || !target} />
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
              <Select value={target} options={targets.map((t) => ({ value: t.name, label: t.name, desc: t.config.kind === 'numeric' ? 'number' : 'category' }))} onChange={(v) => v && set({ target: v })} />
            </div>
            <div className="field">
              <label>Predict</label>
              <Segmented size="sm" value={task} onChange={(v) => set({ task: v })} options={[
                { value: 'regression', label: 'A number', title: numericTarget ? 'Regression: predict the value of the target' : 'Needs a numeric target' },
                { value: 'classification', label: 'A category', title: 'Classification: predict which class (level) a row belongs to' },
              ]} />
              {!numericTarget && <div className="field-hint">{target} is categorical, so it is predicted as a category.</div>}
            </div>
            <div className="field">
              <label>Model</label>
              <ChoiceCards value={st.model} onChange={(v) => set({ model: v })} options={[
                {
                  value: 'icl', icon: <Sparkles size={13} />, title: 'Pre-trained AI', badge: !many ? 'recommended' : undefined,
                  desc: <>No training: TabICLv2 reads example rows of your data and predicts. Usually the most accurate up to tens of thousands of rows.{pre && !pre.ready ? ` Downloads once (${pre.size_mb} MB).` : ''}</>,
                },
                { value: 'nn', icon: <Brain size={13} />, title: 'Neural network', desc: 'TabM, trained on your data. Good for medium and large tables.' },
                { value: 'gbm', icon: <Trees size={13} />, title: 'Gradient boosting', badge: many ? 'recommended' : undefined, desc: 'Decision trees, trained on your data. Fast, uses every row - a strong all-rounder.' },
              ]} />
            </div>
            <div className="field">
              <label>Effort</label>
              <ChoiceCards value={st.preset} onChange={(v) => set({ preset: v })} options={[
                { value: 'quick', title: 'Quick', desc: EFFORT[st.model].quick },
                { value: 'thorough', title: 'Thorough', desc: EFFORT[st.model].thorough },
              ]} />
            </div>
            <CvSelect value={st.cv} onChange={(v) => set({ cv: v })} />
          </div>
        </Card>}
        {data && m && (
          <Card tight title="Cross-validated performance">
            <div className="kpis">
              {isReg ? (
                <>
                  <Kpi label="R² (CV)" value={numOr(m.r2)} sub={`PLS ${numOr(pls.r2)}`} accent />
                  <Kpi label="RMSE (CV)" value={numOr(m.rmse)} sub={`PLS ${numOr(pls.rmse)}`} />
                </>
              ) : (
                <>
                  <Kpi label="Accuracy (CV)" value={numOr(m.accuracy)} sub={`PLS-DA ${numOr(pls.accuracy)}`} accent />
                  <Kpi label="Balanced acc." value={numOr(m.balanced_accuracy)} sub={`chance ${numOr(1 / data.classes.length, 2)}`} />
                </>
              )}
            </div>
            <CompareTable data={data} others={others} onPick={(m) => set({ model: m })} />
            <div className="side-note" style={{ marginTop: 12 }}>
              {data.model_info.architecture}
              {data.model_info.params ? ` · ${data.model_info.params.toLocaleString()} parameters` : ''}
              <br />
              {data.cv.desc} · {data.n_obs.toLocaleString()} rows{data.n_scored && data.n_scored < data.n_obs ? ` (${data.n_scored.toLocaleString()} scored)` : ''} · {data.n_vars} variables · {data.seconds} s
            </div>
          </Card>
        )}
        {data?.notes?.length > 0 && <Notes items={data.notes} />}
      </div>
      <div className="mv-main">
        {stale && <StaleBar onRun={train} text="Dataset settings changed since this model was trained." />}
        <div className="mv-tabs">
          <PageTabs
            value={tab}
            onChange={(v) => set({ tab: v })}
            options={[
              { value: 'pred', label: isReg || !data ? 'Observed vs predicted' : 'Confusion matrix', icon: isReg || !data ? <Crosshair size={13} /> : <Grid3x3 size={13} /> },
              ...(hasTime ? [{ value: 'time' as const, label: 'Over time', icon: <Clock3 size={13} /> }] : []),
              { value: 'imp', label: 'Importance', icon: <BarChart3 size={13} /> },
              { value: 'curves', label: 'Response curves', icon: <Spline size={13} /> },
              ...(data?.model === 'nn' ? [{ value: 'train' as const, label: 'Training', icon: <Activity size={13} /> }] : []),
            ]}
          />
          <div className="spacer" />
          {data && isReg && (tab === 'pred' || tab === 'time') && <Segmented size="sm" value={st.showPls ? 'both' : 'model'} onChange={(v) => set({ showPls: v === 'both' })} options={[{ value: 'model', label: SHORT[data.model as Model] }, { value: 'both', label: '+ PLS' }]} />}
        </div>
        {!data ? (
          <Card className="plot-card" style={{ flex: 1 }}>
            <EmptyState icon={st.model === 'icl' ? <Sparkles size={26} /> : st.model === 'nn' ? <Brain size={26} /> : <Trees size={26} />} title={job ? 'Working…' : `${MODEL_NAME[st.model]} for ${target}`}>
              {job
                ? 'This runs in the background - you can look at other pages meanwhile.'
                : st.model === 'icl'
                  ? 'Press Run model. Each part of the data is predicted by the pre-trained model from examples of the other parts - no training. PLS is computed alongside for comparison.'
                  : 'Press Train model. Each part of the data is predicted by a model trained on the other parts. PLS is computed alongside for comparison.'}
            </EmptyState>
          </Card>
        ) : tab === 'pred' ? (
          isReg ? <PredView data={data} showPls={st.showPls} /> : <ConfusionView data={data} />
        ) : tab === 'time' ? (
          <TimeView data={data} showPls={st.showPls} />
        ) : tab === 'imp' ? (
          <ImportanceView data={data} />
        ) : tab === 'curves' ? (
          <CurvesView data={data} />
        ) : (
          <Card flush className="plot-card" style={{ flex: 1 }} title="Training curves" sub="Loss per epoch for every cross-validation fold · the model of the epoch with the lowest validation loss is kept (early stopping)">
            <div className="plot-area" style={{ padding: 6 }}><LossPlot curves={data.history} /></div>
          </Card>
        )}
      </div>
    </div>
  )
}

const EFFORT: Record<Model, Record<'quick' | 'thorough', string>> = {
  icl: { quick: 'Up to 3,000 example rows, 4 views - about 1-3 min.', thorough: 'Up to 10,000 example rows, 8 views - more accurate, several minutes and more memory.' },
  nn: { quick: 'Smaller network, up to 8,000 rows per fold - about a minute.', thorough: 'Larger network, up to 30,000 rows per fold - several minutes.' },
  gbm: { quick: 'Up to 300 trees - seconds.', thorough: 'Up to 800 trees, up to 30,000 rows per fold.' },
}

function CompareTable({ data, others, onPick }: { data: any; others: any[]; onPick: (m: Model) => void }) {
  const isReg = data.task === 'regression'
  const metric = (m: any) => (isReg ? m.r2 : m.accuracy)
  const rows: { name: string; m: any; model?: Model }[] = [{ name: SHORT[data.model as Model], m: data.metrics.model }]
  for (const o of others) if (o.task === data.task && o.cv?.desc === data.cv.desc) rows.push({ name: SHORT[o.model as Model], m: o.metrics.model, model: o.model })
  rows.push({ name: isReg ? 'PLS' : 'PLS-DA', m: data.metrics.pls })
  return (
    <>
      <Verdict rows={rows.map((r) => ({ name: r.name, v: metric(r.m) }))} metric={isReg ? 'R²' : 'accuracy'} />
      <table className="tbl cmp-tbl" style={{ marginTop: 8 }}>
        <thead>
          <tr><th>Same folds</th><th className="num">{isReg ? 'R²' : 'Acc.'}</th><th className="num">{isReg ? 'RMSE' : 'Bal. acc.'}</th></tr>
        </thead>
        <tbody>
          {rows.map((r, i) => (
            <tr key={r.name} className={i ? 'muted' : ''} style={r.model ? { cursor: 'pointer' } : undefined} title={r.model ? `Show the ${r.name} result` : undefined} onClick={() => r.model && onPick(r.model)}>
              <td>{r.name}</td>
              <td className="num">{numOr(metric(r.m))}</td>
              <td className="num">{numOr(isReg ? r.m.rmse : r.m.balanced_accuracy)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </>
  )
}

function PredView({ data, showPls }: { data: any; showPls: boolean }) {
  const theme = useApp((s) => s.theme)
  const fig = useMemo(() => {
    const t = tokens()
    const obs: number[] = data.pred.observed
    const pred: number[] = data.pred.predicted
    const fin = [...obs, ...pred, ...(showPls ? data.pred.pls : [])].filter((v: any) => v !== null)
    const lo = Math.min(...fin)
    const hi = Math.max(...fin)
    const pad = (hi - lo) * 0.04
    const size = obs.length > 5000 ? 4 : 6
    const traces: any[] = [{ type: 'scatter', mode: 'lines', x: [lo - pad, hi + pad], y: [lo - pad, hi + pad], line: { color: t.text3, dash: 'dash', width: 1.2 }, hoverinfo: 'skip', showlegend: false }]
    if (showPls) traces.push({ type: 'scattergl', mode: 'markers', name: 'PLS', x: obs, y: data.pred.pls, marker: { color: hexToRgba(t.blue, 0.45), size, line: { width: 0 } }, hovertemplate: 'observed %{x:.4g}<br>PLS %{y:.4g}<extra></extra>' })
    traces.push({ type: 'scattergl', mode: 'markers', name: MODEL_NAME[data.model as Model], x: obs, y: pred, text: data.pred.labels, marker: { color: t.accent, size, opacity: 0.7, line: { width: 0 } }, hovertemplate: '%{text}<br>observed %{x:.4g}<br>predicted %{y:.4g}<extra></extra>' })
    return { data: traces, layout: layout({ showlegend: showPls, legend: { orientation: 'h', y: 1.02, yanchor: 'bottom' }, xaxis: { title: { text: `Observed ${data.target}` } }, yaxis: { title: { text: `Cross-validated prediction` }, scaleanchor: 'x' } }) }
  }, [data, showPls, theme])
  const m = data.metrics.model
  return (
    <Card flush className="plot-card" style={{ flex: 1 }} title={`${data.target}: observed vs cross-validated prediction`} sub={`R² ${numOr(m.r2)} · RMSE ${numOr(m.rmse)} · MAE ${numOr(m.mae)} · each point predicted by a model that did not see it`}>
      <div className="plot-area" style={{ padding: 6 }}><Plot data={fig.data} layout={fig.layout} exportName={`predict_${data.model}_${data.target}`} /></div>
    </Card>
  )
}

function TimeView({ data, showPls }: { data: any; showPls: boolean }) {
  const theme = useApp((s) => s.theme)
  const isReg = data.task === 'regression'
  const fig = useMemo(() => {
    const t = tokens()
    const x = data.pred.t.map((v: number) => timeX(v, data.cv.time_kind, data.cv.time_scale))
    const dates = data.cv.time_kind === 'datetime'
    const traces: any[] = []
    if (isReg) {
      traces.push({ type: 'scattergl', mode: 'lines', name: 'Observed', x, y: data.pred.observed, line: { color: t.text3, width: 1.2 }, hovertemplate: '%{x}<br>observed %{y:.4g}<extra></extra>' })
      if (showPls) traces.push({ type: 'scattergl', mode: 'lines', name: 'PLS', x, y: data.pred.pls, line: { color: hexToRgba(t.blue, 0.8), width: 1.2 }, hovertemplate: '%{x}<br>PLS %{y:.4g}<extra></extra>' })
      traces.push({ type: 'scattergl', mode: 'lines', name: 'Prediction (CV)', x, y: data.pred.predicted, line: { color: t.accent, width: 1.4 }, hovertemplate: '%{x}<br>predicted %{y:.4g}<extra></extra>' })
    } else {
      const ok = data.pred.observed.map((o: number, i: number) => o === data.pred.predicted[i])
      traces.push({ type: 'scattergl', mode: 'markers', name: 'Observed class', x, y: data.pred.observed.map((c: number) => data.classes[c]), marker: { color: t.text3, size: 5 } })
      traces.push({ type: 'scattergl', mode: 'markers', name: 'Wrong prediction', x: x.filter((_: any, i: number) => !ok[i]), y: data.pred.predicted.filter((_: any, i: number) => !ok[i]).map((c: number) => data.classes[c]), marker: { color: t.red, size: 6, symbol: 'x' } })
    }
    return { data: traces, layout: layout({ legend: { orientation: 'h', y: 1.02, yanchor: 'bottom' }, xaxis: dates ? { type: 'date' } : { title: { text: data.cv.time_col } }, yaxis: { title: { text: data.target }, ...(isReg ? {} : { type: 'category' }) }, margin: { t: 36 } }) }
  }, [data, showPls, theme])
  return (
    <Card flush className="plot-card" style={{ flex: 1 }} title="Observed and cross-validated prediction over time" sub={`Time axis: ${data.cv.time_col} · each time block is predicted by a model trained on the other periods`}>
      <div className="plot-area" style={{ padding: 6 }}><Plot data={fig.data} layout={fig.layout} exportName={`predict_time_${data.target}`} /></div>
    </Card>
  )
}

function ConfusionView({ data }: { data: any }) {
  const theme = useApp((s) => s.theme)
  const fig = useMemo(() => {
    const t = tokens()
    const cm: number[][] = data.metrics.model.confusion
    const rowSum = cm.map((r) => r.reduce((a, b) => a + b, 0) || 1)
    const z = cm.map((r, i) => r.map((v) => v / rowSum[i]))
    return {
      data: [{
        type: 'heatmap', x: data.classes, y: data.classes, z, zmin: 0, zmax: 1, colorscale: [[0, t.well], [1, t.accent]], showscale: false,
        text: cm.map((r, i) => r.map((v, j) => `${v.toLocaleString()}<br>${Math.round(z[i][j] * 100)}%`)), texttemplate: '%{text}', textfont: { size: 12 },
        hovertemplate: 'true %{y} → predicted %{x}<br>%{text}<extra></extra>',
      }],
      layout: layout({ xaxis: { title: { text: 'Predicted class' }, type: 'category', side: 'bottom' }, yaxis: { title: { text: 'True class' }, type: 'category', autorange: 'reversed' } }),
    }
  }, [data, theme])
  const m = data.metrics.model
  return (
    <Card flush className="plot-card" style={{ flex: 1 }} title="Confusion matrix (cross-validated)" sub={`Accuracy ${numOr(m.accuracy)} · balanced accuracy ${numOr(m.balanced_accuracy)} · macro F1 ${numOr(m.macro_f1)} · rows sum to 100%`}>
      <div className="plot-area" style={{ padding: 6 }}><Plot data={fig.data} layout={fig.layout} exportName={`confusion_${data.target}`} /></div>
    </Card>
  )
}

function ImportanceView({ data }: { data: any }) {
  const theme = useApp((s) => s.theme)
  const fig = useMemo(() => {
    const t = tokens()
    const imp = data.importance.slice(0, 40)
    return {
      data: [{
        type: 'bar', x: imp.map((r: any) => r.name), y: imp.map((r: any) => r.value), error_y: { type: 'data', array: imp.map((r: any) => r.sd), color: t.text3, thickness: 1.2, width: 3 },
        marker: { color: imp.map((r: any) => (r.value > 0 ? t.accent : t.muted)), line: { width: 0 } },
        hovertemplate: '<b>%{x}</b><br>%{y:.4f}<extra></extra>',
      }],
      layout: layout({ margin: { b: 110 }, bargap: 0.3, xaxis: { type: 'category', tickangle: -45 }, yaxis: { title: { text: data.importance_metric }, zeroline: true } }),
    }
  }, [data, theme])
  return (
    <Card flush className="plot-card" style={{ flex: 1 }} title="Permutation importance" sub={`How much the cross-validated score drops when a variable is scrambled (error bars: spread over folds). Correlated variables share their importance.`}>
      <div className="plot-area" style={{ padding: 6 }}><Plot data={fig.data} layout={fig.layout} exportName={`importance_${data.model}_${data.target}`} /></div>
    </Card>
  )
}

function CurvesView({ data }: { data: any }) {
  if (!data.curves.length)
    return (
      <Card className="plot-card" style={{ flex: 1 }}>
        <EmptyState icon={<Spline size={26} />} title="No response curves">They are drawn for the most important numeric variables - none had a positive importance.</EmptyState>
      </Card>
    )
  return (
    <Card flush className="plot-card" style={{ flex: 1, display: 'flex', flexDirection: 'column' }} title="Response curves (partial dependence)"
      sub={`Average prediction of ${data.target} when one variable is varied over its observed range (2nd-98th percentile) and all others stay as observed · shaded: middle 50% of the data`}>
      <div className="curve-grid">
        {data.curves.map((c: any) => <CurveCell key={c.name} c={c} data={data} />)}
      </div>
    </Card>
  )
}

function CurveCell({ c, data }: { c: any; data: any }) {
  const theme = useApp((s) => s.theme)
  const fig = useMemo(() => {
    const t = tokens()
    const isReg = data.task === 'regression'
    const traces: any[] = isReg
      ? [{ type: 'scatter', mode: 'lines', x: c.x, y: c.y, line: { color: t.accent, width: 2.4, shape: 'spline' }, hovertemplate: `${c.name} %{x:.4g}<br>${data.target} %{y:.4g}<extra></extra>` }]
      : c.y.map((ys: number[], k: number) => ({ type: 'scatter', mode: 'lines', name: data.classes[k], x: c.x, y: ys, line: { width: 2, shape: 'spline' }, hovertemplate: `${c.name} %{x:.4g}<br>P(${data.classes[k]}) %{y:.3f}<extra></extra>` }))
    return {
      data: traces,
      layout: layout({
        margin: { l: 44, r: 8, t: 6, b: 34 }, showlegend: !isReg && c.y.length <= 6, legend: { orientation: 'h', y: 1.1, font: { size: 9 } },
        xaxis: { title: { text: c.transform ? `${c.transform}` : '' } }, yaxis: { title: { text: isReg ? '' : 'probability' } },
        shapes: [{ type: 'rect', xref: 'x', yref: 'paper', x0: c.x_obs[1], x1: c.x_obs[3], y0: 0, y1: 1, fillcolor: hexToRgba(t.accent, 0.07), line: { width: 0 }, layer: 'below' }],
      }),
    }
  }, [c, data, theme])
  return (
    <div className="curve-cell">
      <div className="ttl" title={c.name}>{c.name}</div>
      <div style={{ flex: 1, minHeight: 0 }}><Plot data={fig.data} layout={fig.layout} exportName={`response_${c.name}`} /></div>
    </div>
  )
}
